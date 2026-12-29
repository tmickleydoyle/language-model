#!/usr/bin/env python3
"""Convert a local export_span_model snapshot to decoder-only Q8_0 GGUF."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.tokenizer_hf import HFTokenizer
from language_model.training.lm_trainer import load_checkpoint
from scripts import export_llama, import_hf_model
from scripts.complete_python import adapter_layers, mapped_model
from scripts.download_python_data import sha256


def decoder(snapshot, manifest, guard):
    """Only read indexed Llama weights, never the separate span head."""

    def checked(name):
        path = snapshot / name
        if path.is_symlink() or sha256(path) != manifest["sha256"][name]:
            raise ValueError(f"Changed snapshot file: {name}")
        return path

    settings = json.loads(checked("config.json").read_text())
    checked("tokenizer_config.json")
    tok = HFTokenizer(checked("tokenizer.json"))
    tok.check_fingerprint(manifest["tokenizer"], str(snapshot))
    index = json.loads(checked("model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    weights = {}
    for name in sorted(set(index.values())):
        guard()
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("Expected a top-level safetensors shard")
        shard = load_file(checked(name))
        if set(shard) != {key for key, file in index.items() if file == name}:
            raise ValueError(f"Incorrect shard index: {name}")
        weights.update(shard)
    cfg = import_hf_model.model_config(settings, weights, tok.vocab_size)
    if (
        not cfg.tie_embeddings
        or not tok.has_code_tokens
        or settings != export_llama.llama_config(cfg, tok, torch.float16)
        or sum(t.numel() for t in weights.values()) != manifest["decoder_parameters"]
    ):
        raise ValueError("Expected a tied scratch code decoder")
    state = import_hf_model.model_state(weights, cfg)
    return mapped_model(cfg, {"model_state_dict": state}), tok


@torch.inference_mode()
def export(
    snapshot,
    output,
    *,
    adapter=None,
    continuations=(),
    guard=lambda: None,
    reserve=24 << 30,
):
    """Optionally replace the last blocks with a plain continuation of this tail."""
    if continuations and adapter is None:
        raise ValueError("A continuation needs its initial adapter")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if snapshot.resolve() in output.resolve().parents:
        raise ValueError("Do not add files to the verified snapshot")
    guard()
    manifest = json.loads((snapshot / "snapshot.json").read_text())
    model, tok = decoder(snapshot, manifest, guard)
    previous = manifest["adapter_sha256"]
    chain = [adapter, *continuations] if adapter is not None else []
    for index, path in enumerate(chain):
        guard()
        tail = load_checkpoint(path)
        meta = tail["meta"]
        if meta.get("init_adapter") != previous or meta.get("column_aliases"):
            raise ValueError("Expected a literal decoder continuation of this snapshot")
        layers = adapter_layers(model, tail, manifest["parent_sha256"], tok)
        layers.load_state_dict(tail["tail"], assign=True)
        if index + 1 < len(chain):
            previous = sha256(path)
    weights = export_llama.llama_tensors(model.state_dict(), model.config)
    output.parent.mkdir(parents=True, exist_ok=True)
    size = sum(
        t.numel() * 34 // 32 if t.ndim == 2 else t.numel() * 4 for t in weights.values()
    )
    if shutil.disk_usage(output.parent).free < reserve + size + (32 << 20):
        raise RuntimeError("Insufficient storage for GGUF plus reserve")
    export_llama.write_gguf(
        output,
        model.config,
        weights,
        tok,
        snapshot / "tokenizer.json",
        q8_0=True,
        guard=guard,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument(
        "--adapter", type=Path, help="Optional decoder-only continuation"
    )
    parser.add_argument(
        "--continuation",
        action="append",
        default=[],
        type=Path,
        help="Follow-up tail trained from the preceding adapter (repeat in training order)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(
        args.snapshot,
        args.output,
        adapter=args.adapter,
        continuations=args.continuation,
    )
    print(f"Wrote {args.output} (decoder weights only; no span head)")
