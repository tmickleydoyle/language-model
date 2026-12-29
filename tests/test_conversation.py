"""Validate generated labels, anti-overlap checks and the low-rank GGUF contract."""

import json
import random
from collections import Counter

import pytest
import torch

from language_model.config import Config
from language_model.model.gpt import GPTLanguageModel
from scripts import prepare_conversation as data
from scripts import train_conversation as fit
from scripts.download_python_data import sha256
from scripts.qwen_lora import undo_interleave


@pytest.mark.parametrize(
    "op,inputs,result",
    [
        ("median", [-8, 7, 4, 5], "4.5"),
        ("mean", [-2, 3, 8], "3"),
        ("mean", [0, 0, 1], None),
        ("count", [0, 0, 1], "3"),
        ("negative", [-1, -1, 0], "2"),
        ("distinct", [-1, -1, 0], "2"),
        ("min", [4, -2], "-2"),
        ("max", [4, -2], "4"),
        ("range", [4, -2], "6"),
        ("sum", ["0.1", "0.2"], "0.3"),
        ("percent", [12, 250], "30"),
        ("divide", [3, 4], "0.75"),
        ("subtract", [3, 4], "-1"),
        ("profit", [10, 15], "-5"),
        ("growth", [30, 45], "50"),
        ("margin", [100, 60], "40"),
        ("multiply", [45, 10], "450"),
    ],
)
def test_exact_targets(op, inputs, result):
    assert data.numeric_answer(op, inputs) == result


def test_separate_training_and_validation_prompts():
    seen = set()
    blocked = {data.fingerprint("What is the median of 8, 5, 9?")}
    train = data.generate(random.Random(6), 1, blocked, seen)
    val = data.generate(random.Random(7), 1, blocked, seen)
    assert len(seen) == len(train) + len(val)
    assert all(
        data.fingerprint(q.removeprefix(data.HEADER)) not in blocked for q in seen
    )
    for split in (train, val):
        assert Counter(r["kind"] for r in split) == {
            "arithmetic": 95,
            "stats": 150,
            "followup": 36,
            "clarify": 65,
            "direct": 81,
            "pair": 46,
            "code": 22,
        }
        for row in split:
            prompt = row["request"]["prompt"]
            if row["kind"] in ("direct", "code"):
                assert not prompt.startswith(data.HEADER)
            elif row["kind"] == "clarify":
                assert row["answer"] in (data.MISSING, data.SCOPE, data.INTENT)
            else:
                assert prompt.startswith(data.HEADER)
                call = json.loads(row["answer"])
                ops = call["arguments"]["operations"]
                assert call["name"] == "calculate_statistics" and set(
                    call["arguments"]
                ) == {"operations"}
                assert ops and set(ops) <= data.METRICS.keys() | data.MATH.keys()
                assert (row["kind"] == "pair") == (len(ops) > 1)


def test_adapter_starts_as_identity_and_rotates_only_q_output(tmp_path):
    gguf = pytest.importorskip("gguf")
    cfg = Config(
        n_embd=32,
        n_layer=4,
        n_head=4,
        n_kv_head=2,
        vocab_size=96,
        block_size=64,
        ffn_dim=64,
        dropout=0,
        qk_norm=False,
        device="cpu",
    )
    model = GPTLanguageModel(cfg).eval()
    x = torch.randn(2, 4, cfg.n_embd)
    expected = model.blocks[-1](x)[0].detach()
    factors = fit.attach(model, 3, 4)
    assert len(factors) == 36 and not any(n.startswith("blocks.0.") for n in factors)
    torch.testing.assert_close(model.blocks[-1](x)[0], expected)
    assert all(p.requires_grad == (k in factors) for k, p in model.named_parameters())
    with torch.no_grad():
        for v in factors.values():
            v.normal_()
    path = tmp_path / "pilot.gguf"
    fit.export(cfg, factors, path, 4)
    reader = gguf.GGUFReader(path)
    assert reader.fields["general.type"].contents() == "adapter"
    assert reader.fields["adapter.type"].contents() == "lora"
    assert reader.fields["adapter.lora.alpha"].contents() == 8
    tensors = {t.name: torch.from_numpy(t.data.copy()) for t in reader.tensors}
    assert len(tensors) == 36
    for key in ("q", "v"):
        for side in ("a", "b"):
            value = tensors["blk.3.attn_" + key + ".weight.lora_" + side]
            if key == "q" and side == "b":
                value = undo_interleave(value, 4)
            torch.testing.assert_close(
                value, factors["blocks.3.attention." + key + "_proj." + side]
            )
    digest = sha256(path)
    with pytest.raises(FileExistsError):
        fit.export(cfg, factors, path, 4)
    with pytest.raises(ValueError, match="verified"):
        fit.decoder(path, lambda: None)
    assert sha256(path) == digest


def test_merged_update_and_in_memory_gguf(tmp_path):
    import io

    import numpy as np

    gguf = pytest.importorskip("gguf")
    from scripts.merge_conversation import merged_matrix, write_stream

    x = np.arange(64, dtype=np.float32).reshape(2, 32)
    a = np.full((1, 32), 3.0, dtype=np.float32)
    b = np.array([[1.0], [-1.0]], dtype=np.float32)
    result = merged_matrix(x, a, b, 2.0)
    np.testing.assert_array_equal(result[0], x[0] + 6)
    np.testing.assert_array_equal(result[1], x[1] - 6)
    with pytest.raises(ValueError, match="Mismatched"):
        merged_matrix(x, b, a, 2.0)
    writer = gguf.GGUFWriter(None, "llama")
    writer.add_name("local")
    writer.add_tensor("output_norm.weight", x[0])
    kind = gguf.GGMLQuantizationType.Q5_0
    quantized = gguf.quantize(result, kind)
    writer.add_tensor("token_embd.weight", quantized, raw_dtype=kind)
    stream = io.BytesIO()
    write_stream(writer, stream)
    with pytest.raises(ValueError, match="empty stream"):
        write_stream(writer, stream)
    file = tmp_path / "merged.gguf"
    file.write_bytes(stream.getvalue())
    reader = gguf.GGUFReader(file)
    assert reader.fields["general.name"].contents() == "local"
    assert reader.tensors[1].tensor_type == kind
    np.testing.assert_array_equal(reader.tensors[0].data, x[0])
    np.testing.assert_array_equal(reader.tensors[1].data, quantized)
