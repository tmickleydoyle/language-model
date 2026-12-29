"""Tiny, offline Hugging Face round trip for the copy-enabled decoder."""

import json

import pytest
import torch

from language_model.config import Config
from language_model.model.gpt import GPTLanguageModel
from scripts import complete_python, span_copy
from scripts.download_python_data import sha256


@pytest.fixture
def span_bundle(tmp_path, code_tokenizer, code_tokenizer_dir):
    pytest.importorskip("safetensors")
    from scripts.export_span_model import export

    tok = code_tokenizer
    cfg = Config(
        vocab_size=tok.vocab_size,
        n_layer=3,
        n_embd=32,
        n_head=2,
        n_kv_head=1,
        ffn_dim=32,
        block_size=128,
        dropout=0.0,
        device="cpu",
        qk_norm=False,
    )
    model = GPTLanguageModel(cfg).eval()
    parent = tmp_path / "base.pth"
    torch.save(
        dict(
            config=cfg.to_dict(),
            tokenizer=tok.fingerprint,
            model_state_dict=model.state_dict(),
            optimizer_state_dict={"unused": torch.zeros(2)},
        ),
        parent,
    )
    adapter = tmp_path / "tail.pth"
    model.span_copy = span_copy.SpanCopy(cfg.n_embd).eval()
    with torch.no_grad():
        model.norm.weight.fill_(0.5)
        # Force a reproducible copy of prompt token zero for each decision.
        for p in model.span_copy.parameters():
            p.zero_()
        model.span_copy.gate.bias.fill_(1.0)
    modules = torch.nn.ModuleList([*model.blocks[-2:], model.norm, model.span_copy])
    torch.save(
        dict(
            step=42,
            meta=dict(
                parent=sha256(parent),
                depth=2,
                tail_only=True,
                span_copy=1,
                tokenizer=tok.fingerprint,
            ),
            tail=modules.state_dict(),
        ),
        adapter,
    )
    dest = tmp_path / "bundle"
    info = export(
        parent, adapter, code_tokenizer_dir, dest, shard_bytes=4096, reserve=0
    )
    return model, parent, adapter, dest, info


def test_export_includes_learned_tail_and_copy_actions(
    span_bundle, code_tokenizer, code_tokenizer_dir
):
    pytest.importorskip("transformers")
    from safetensors.torch import load_file

    from scripts.export_span_model import export
    from scripts.tmd1 import TMD1

    model, parent, adapter, dest, info = span_bundle
    cfg, tok = model.config, code_tokenizer
    assert info["step"] == 42 and not list(dest.rglob("*.pth"))
    assert all(sha256(dest / k) == v for k, v in info["sha256"].items())
    index = json.loads((dest / "model.safetensors.index.json").read_text())
    name = "model.norm.weight"
    assert torch.all(load_file(dest / index["weight_map"][name])[name] == 0.5)
    assert not any("optimizer" in k or "copy" in k for k in index["weight_map"])
    portable = TMD1(dest)
    for mode, txt, suffix in [
        ("prefix", "alpha = 1", ""),
        ("prompt", "Sum `x`. <|im_end|>", ""),
        ("infill", "a" * 200, "b" * 200),
    ]:
        req = dict(mode=mode, prefix=txt, prompt=txt, suffix=suffix, max_new_tokens=3)
        ids, stop, cap = complete_python.generation_inputs(cfg, tok, req)
        assert portable._encode(mode, txt, suffix, 125) == (ids, stop)
        actual = portable.complete(txt, mode=mode, suffix=suffix, max_new_tokens=3)
        assert actual == complete_python.probe_batch(model, tok, [(ids, stop, cap)])[0]
    with pytest.raises(FileExistsError):
        export(parent, adapter, code_tokenizer_dir, dest, reserve=0)


def test_ollama_uses_only_the_merged_decoder(span_bundle, tmp_path, code_tokenizer):
    gguf = pytest.importorskip("gguf")
    from scripts.export_llama import interleave_rotary_pairs
    from scripts.export_ollama import export

    model, _, _, dest, _ = span_bundle
    path = tmp_path / "decoder.gguf"
    export(dest, path, reserve=0)
    reader = gguf.GGUFReader(path)
    weights = {t.name: t for t in reader.tensors}
    assert len(weights) == 2 + 9 * model.config.n_layer
    assert "output.weight" not in weights
    assert (weights["output_norm.weight"].data == 0.5).all()
    assert weights["token_embd.weight"].tensor_type == gguf.GGMLQuantizationType.Q8_0
    for projection, heads in [("q", 2), ("k", 1)]:
        source = getattr(model.blocks[0].attention, projection + "_proj").weight
        expected = interleave_rotary_pairs(source.detach().half().float(), heads)
        tensor = weights[f"blk.0.attn_{projection}.weight"]
        actual = gguf.dequantize(tensor.data, tensor.tensor_type)
        torch.testing.assert_close(
            torch.from_numpy(actual), expected, atol=0.002, rtol=0.01
        )
    assert reader.fields[
        "tokenizer.ggml.eot_token_id"
    ].contents() == code_tokenizer.special_id("<|im_end|>")
    assert not reader.fields["tokenizer.ggml.add_bos_token"].contents()
    with pytest.raises(FileExistsError):
        export(dest, path, reserve=0)
    with pytest.raises(ValueError, match="verified snapshot"):
        export(dest, dest / "bad.gguf", reserve=0)
    (dest / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed snapshot"):
        export(dest, tmp_path / "bad.gguf", reserve=0)


def test_ollama_requires_a_matching_plain_continuation(span_bundle, tmp_path):
    gguf = pytest.importorskip("gguf")
    from scripts.export_ollama import export

    model, _, adapter, dest, info = span_bundle
    path = tmp_path / "continued.gguf"
    with pytest.raises(ValueError, match="continuation"):
        export(dest, path, adapter=adapter, reserve=0)
    tail = torch.load(adapter, weights_only=True)
    tail["meta"]["init_adapter"] = info["adapter_sha256"]
    tail["meta"].pop("span_copy")
    modules = torch.nn.ModuleList([*model.blocks[-2:], model.norm])
    tail["tail"] = modules.state_dict()
    tail["tail"]["2.weight"] = torch.full_like(model.norm.weight, 0.75)
    plain = tmp_path / "plain.pth"
    torch.save(tail, plain)
    export(dest, path, adapter=plain, reserve=0)
    tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}
    assert (tensors["output_norm.weight"].data == 0.75).all()

    further = tmp_path / "tools.pth"
    tool_file = tmp_path / "tools.gguf"
    with pytest.raises(ValueError, match="initial adapter"):
        export(dest, tool_file, continuations=[further], reserve=0)
    with pytest.raises(ValueError, match="continuation"):
        export(dest, tool_file, adapter=plain, continuations=[plain], reserve=0)
    tail["meta"]["init_adapter"] = sha256(plain)
    tail["tail"]["2.weight"] = torch.full_like(model.norm.weight, 0.25)
    torch.save(tail, further)
    last = tmp_path / "last.pth"
    tail["meta"]["init_adapter"] = sha256(further)
    tail["tail"]["2.weight"] = torch.full_like(model.norm.weight, 0.125)
    torch.save(tail, last)
    with pytest.raises(ValueError, match="continuation"):
        export(dest, tool_file, adapter=plain, continuations=[last], reserve=0)
    export(dest, tool_file, adapter=plain, continuations=[further, last], reserve=0)
    tensors = {t.name: t for t in gguf.GGUFReader(tool_file).tensors}
    assert (tensors["output_norm.weight"].data == 0.125).all()
