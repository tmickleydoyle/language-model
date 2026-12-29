#!/usr/bin/env python3
"""Merge a scratch Python span adapter into a fresh local HF snapshot."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.training.lm_trainer import load_checkpoint
from scripts import export_llama as llama
from scripts.complete_python import adapter_layers, mapped_model
from scripts.download_python_data import sha256

GIB = 1 << 30


def partition(tensors, limit):
    """Account for stored FP16 bytes. Do not materialize a second full model."""
    chunks = []
    held = 0
    for name, tensor in tensors.items():
        size = 2 * tensor.numel()
        if not chunks or held + size > limit:
            chunks.append([])
            held = 0
        chunks[-1].append(name)
        held += size
    return chunks


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


@torch.inference_mode()
def export(
    parent,
    adapter,
    tokenizer,
    output,
    *,
    guard=lambda: None,
    shard_bytes=512 << 20,
    reserve=24 * GIB,
):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    guard()
    config, checkpoint, tok = llama.load_llama(parent, tokenizer)
    if (
        checkpoint.get("imported_from")
        or not config.tie_embeddings
        or not tok.has_code_tokens
    ):
        raise ValueError("Expected scratch code model with tied weights")
    tail = load_checkpoint(adapter)
    model = mapped_model(config, checkpoint)
    digest = sha256(parent)
    layers = adapter_layers(model, tail, digest, tok, load_spans=True)
    if not hasattr(model, "span_copy") or model.column_aliases:
        raise ValueError("Expected a literal span-copy adapter")
    layers.load_state_dict(tail["tail"], assign=True)
    model.requires_grad_(False).eval()
    weights = llama.llama_tensors(model.state_dict(), config)
    head = {k: v.float().contiguous() for k, v in model.span_copy.state_dict().items()}
    if not all(torch.isfinite(t).all() for t in head.values()):
        raise ValueError("Nonfinite pointer parameters")
    total = sum(v.numel() * 2 for v in weights.values())
    required = (
        total + sum(v.numel() * v.element_size() for v in head.values()) + (32 << 20)
    )
    if shutil.disk_usage(output.parent).free < reserve + required:
        raise RuntimeError("Insufficient storage for the snapshot plus reserve")
    guard()
    output.mkdir()
    shard_names = {}
    groups = partition(weights, shard_bytes)
    for i, group in enumerate(groups, 1):
        guard()
        block = {name: weights[name].to(torch.float16).contiguous() for name in group}
        if not all(torch.isfinite(t).all() for t in block.values()):
            raise ValueError("Nonfinite FP16 weight")
        filename = f"model-{i:05}-of-{len(groups):05}.safetensors"
        save_file(block, str(output / filename), metadata={"format": "pt"})
        del block
        shard_names.update(dict.fromkeys(group, filename))
        print(filename, flush=True)
    write_json(
        output / "model.safetensors.index.json",
        dict(metadata=dict(total_size=total), weight_map=shard_names),
    )
    (output / "span_copy").mkdir()
    save_file(
        head, str(output / "span_copy/head.safetensors"), metadata={"format": "pt"}
    )
    shutil.copyfile(tokenizer / "tokenizer.json", output / "tokenizer.json")
    shutil.copyfile(Path(__file__).with_name("tmd1.py"), output / "tmd1.py")
    write_json(output / "config.json", llama.llama_config(config, tok, torch.float16))
    write_json(output / "tokenizer_config.json", llama.tokenizer_config(config, tok))
    write_json(output / "generation_config.json", llama.generation_config(tok))
    guard()
    manifest = dict(
        parent_sha256=digest,
        adapter_sha256=sha256(adapter),
        step=tail["step"],
        tokenizer=tok.fingerprint,
        decoder_parameters=sum(t.numel() for t in weights.values()),
        pointer_parameters=sum(t.numel() for t in head.values()),
        sha256={
            p.relative_to(output).as_posix(): sha256(p)
            for p in sorted(output.rglob("*"))
            if p.is_file()
        },
    )
    write_json(output / "snapshot.json", manifest)
    guard()
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("parent", "adapter", "tokenizer", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    print(export(**vars(parser.parse_args())))
