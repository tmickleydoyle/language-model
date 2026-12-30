"""Exercise hand-authored targets only. Never execute a model completion."""

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from language_model.config import Config
from language_model.model.gpt import GPTLanguageModel
from scripts import merge_conversation as merge
from scripts import prepare_applications as apps
from scripts import train_applications as launch
from scripts import train_conversation as fit
from scripts.download_python_data import sha256
from scripts.export_llama import llama_tensors, write_gguf
from scripts.train_python import GIB


def run_reference(tmp_path, src, data, *args):
    return subprocess.run(
        [sys.executable, "-I", "-B", "-S", "-c", src, *args],
        cwd=tmp_path,
        input=data,
        text=True,
        capture_output=True,
        timeout=10,
    )


@pytest.mark.parametrize("fmt", apps.READERS)
@pytest.mark.parametrize(
    "metric,expected", [("total", 18), ("average", 6), ("median", 4), ("range", 10)]
)
def test_authored_applications(tmp_path, fmt, metric, expected):
    source = apps.application(fmt, "region", "price", metric)
    values = [2, 4, 12, -1, "NaN", None]
    data = (
        json.dumps([{"region": " south ", "price": v} for v in values])
        if fmt == "JSON"
        else "region,price\n" + "".join(f" south ,{v}\n" for v in values)
    )
    result = run_reference(tmp_path, source, data, "--minimum", "2")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "groups": {"south": {"count": 3, metric: expected}},
        "skipped": 2,
    }
    fail = run_reference(tmp_path, source, data, "--strict")
    assert fail.returncode == 2 and not fail.stdout and "record 5" in fail.stderr
    if metric == "median":
        (tmp_path / "input").write_text(data)
        csv = run_reference(
            tmp_path, source, "", "input", "--format", "csv", "--minimum", "2"
        )
        assert csv.returncode == 0 and csv.stdout.splitlines() == [
            "region,count,median",
            "south,3,4.0",
        ]
        assert run_reference(tmp_path, source, "", "--self-test").returncode == 0


def test_training_admission(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(launch.sys, "platform", "darwin")
    vm = {"Pages free": 7 * GIB, "File-backed pages": 6 * GIB, "Swapouts": 0}
    monkeypatch.setattr(launch, "vm_bytes", lambda: vm.copy())
    usage = SimpleNamespace(free=27 * GIB)
    monkeypatch.setattr(launch.shutil, "disk_usage", lambda p: usage)
    with pytest.raises(RuntimeError, match="14 GiB"):
        launch.training_guard(tmp_path, tmp_path / "fit")
    vm["Pages free"] += 2 * GIB
    usage.free = 24 * GIB
    with pytest.raises(RuntimeError, match="24.25"):
        launch.training_guard(tmp_path, tmp_path / "fit")
    usage.free = 26 * GIB
    guard = launch.training_guard(tmp_path, tmp_path / "fit")
    vm["Swapouts"] = 129 * 1024**2
    with pytest.raises(MemoryError):
        guard()
    (tmp_path / "STOP").touch()
    with pytest.raises(InterruptedError):
        guard()


def test_ollama_profile():
    release = Path(__file__).resolve().parents[1] / "releases"
    model = (release / "tmd1-2b-v1.1" / "Modelfile").read_text()
    assert model.split('"""')[1] == (release / "tmd1-2b" / "template").read_text()
    assert f"PARAMETER num_ctx {apps.CONTEXT}" in model.splitlines()
    assert f"PARAMETER num_predict {apps.OUTPUT}" in model.splitlines()
    assert "FROM ./tmd1-2b-v1.1-Q5_0.gguf" in model.splitlines()
    assert apps.CONTEXT == 4096 and apps.OUTPUT == 2048


def test_long_training_and_export(
    tmp_path, monkeypatch, code_tokenizer, code_tokenizer_dir
):
    gguf = pytest.importorskip("gguf")
    tok = code_tokenizer

    def tiny(_):
        return Config(
            n_embd=32,
            n_head=2,
            n_kv_head=1,
            ffn_dim=64,
            n_layer=4,
            vocab_size=tok.vocab_size,
            block_size=1024,
            device="cpu",
            dropout=0,
            qk_norm=False,
        )

    config = tiny(0)
    parent = GPTLanguageModel(config).eval()
    base = tmp_path / "parent.gguf"
    write_gguf(
        base,
        config,
        llama_tensors(parent.state_dict(), config),
        tok,
        code_tokenizer_dir / "tokenizer.json",
        q8_0=True,
    )
    # First convert the tiny Q8 base to a mixed Q5/Q8 file, just like v1.0.
    original = gguf.GGUFReader(base)
    writer = gguf.GGUFWriter(None, "llama")
    for key, field in original.fields.items():
        if not key.startswith("GGUF.") and key != "general.architecture":
            writer.add_key_value(key, field.contents(), *field.types)
    q = gguf.GGMLQuantizationType
    for tensor in original.tensors:
        kind, value = tensor.tensor_type, tensor.data
        if tensor.name.startswith("blk.0.") and kind == q.Q8_0:
            value = gguf.quantize(gguf.dequantize(value, kind), q.Q5_0)
            kind = q.Q5_0
        writer.add_tensor(tensor.name, value, raw_dtype=kind)
    base = tmp_path / "mixed.gguf"
    with base.open("xb") as stream:
        merge.write_stream(writer, stream)
    digest = sha256(base)
    for module in (merge, fit):
        monkeypatch.setattr(module, "APPLICATION_BASE", digest)
    monkeypatch.setattr(fit, "shape", tiny)
    monkeypatch.setattr(fit, "TOKENIZER", tok.fingerprint)
    manifest = {
        "context": 4096,
        "max_new_tokens": 2048,
        "tokenizer": tok.fingerprint,
        "splits": {},
    }
    for split in ("train", "validation"):
        line = "print(1)\n"
        row = dict(
            kind="application",
            request=dict(mode="prompt", prompt=split + " 1" * 600),
            answer="# " + split + "\n" + line * (1500 // len(tok.encode_literal(line))),
        )
        data = tmp_path / (split + ".jsonl")
        data.write_text(json.dumps(row) + "\n")
        manifest["splits"][split] = {"sha256": sha256(data)}
    (tmp_path / "source.json").write_text(json.dumps(manifest))
    pilot = tmp_path / "pilot"
    threads = torch.get_num_threads()
    try:
        report = fit.train(
            base, code_tokenizer_dir, tmp_path, pilot, lambda: None, applications=True
        )
    finally:
        torch.set_num_threads(threads)
    assert report["context"] == 4096 and report["history"][-1]["steps"] == 4
    buf = io.BytesIO()
    merge.write_stream(merge.assemble(base, pilot), buf)
    out = tmp_path / "model.gguf"
    out.write_bytes(buf.getvalue())
    reader = gguf.GGUFReader(out)
    assert reader.fields["llama.context_length"].contents() == 4096
    assert reader.fields["llama.rope.freq_base"].contents() == 41829
    previous = {t.name: t.data for t in gguf.GGUFReader(base).tensors}
    changes = {t.name for t in reader.tensors if not (t.data == previous[t.name]).all()}
    assert changes and not any(k.startswith("blk.0.") for k in changes)
    assert any(
        t.name.startswith("blk.0.") and t.tensor_type == q.Q5_0 for t in reader.tensors
    )
    assert sha256(base) == digest
    with torch.inference_mode():
        net = fit.decoder(base, lambda: None, applications=True)
        x = torch.zeros((1, 4096), dtype=torch.long)
        assert net(x)[0].shape[:2] == (1, 4096)
        with pytest.raises(ValueError, match="block_size"):
            net(torch.zeros((1, 4097), dtype=torch.long))
    report["context"] = 1024
    (pilot / "metrics.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="training settings"):
        merge.assemble(base, pilot)
