"""Merge the conversational LoRA into a standalone GGUF for runtimes without adapters."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.download_python_data import sha256
from scripts.prepare_applications import CONTEXT, OUTPUT
from scripts.train_conversation import (
    APPLICATION_BASE,
    APPLICATION_THETA,
    BASE,
    DEPTH,
    RANK,
)


def merged_matrix(source, left, right, multiplier):
    # The B factor and the base already share GGUF's interleaved rotary layout.
    if (
        source.shape != (right.shape[0], left.shape[1])
        or right.shape[1] != left.shape[0]
    ):
        raise ValueError("Mismatched low-rank update")
    return source + (right @ left) * multiplier


def assemble(base, pilot, guard=lambda: None):
    import gguf

    metrics = json.loads((pilot / "metrics.json").read_text())
    path = pilot / "adapter.gguf"
    applications = metrics["base"] == APPLICATION_BASE
    if applications and (
        metrics.get("context"),
        metrics.get("rope_base"),
        metrics.get("max_new_tokens"),
    ) != (CONTEXT, APPLICATION_THETA, OUTPUT):
        raise ValueError("Incorrect v1.1 training settings")
    if (
        metrics["base"] not in (BASE, APPLICATION_BASE)
        or sha256(base) != metrics["base"]
        or sha256(path) != metrics["adapter"]
    ):
        raise ValueError("Expected matching base and adapter digests")
    guard()
    model = gguf.GGUFReader(base)
    adapter = gguf.GGUFReader(path)
    if (
        metrics["rank"] != RANK
        or metrics["depth"] != DEPTH
        or adapter.fields["adapter.type"].contents() != "lora"
        or adapter.fields["adapter.lora.alpha"].contents() != 2 * RANK
    ):
        raise ValueError("Unexpected adapter scale")
    updates = {t.name: t.data for t in adapter.tensors}
    first = model.fields["llama.block_count"].contents() - DEPTH
    projections = ("attn_q", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
    targets = {
        f"blk.{i}.{p}.weight" for i in range(first, first + DEPTH) for p in projections
    }
    if set(updates) != {f"{key}.lora_{side}" for side in "ab" for key in targets}:
        raise ValueError("Unexpected layers")
    writer = gguf.GGUFWriter(None, "llama")
    writer.add_name("tmd1-2b-v1.1" if applications else "tmd1-2b-conversation")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q5_0)
    for key, f in model.fields.items():
        if key.startswith("GGUF.") or key in (
            "general.architecture",
            "general.name",
            "general.file_type",
        ):
            continue
        if applications and key == "llama.context_length":
            writer.add_context_length(CONTEXT)
        elif applications and key == "llama.rope.freq_base":
            writer.add_rope_freq_base(APPLICATION_THETA)
        else:
            writer.add_key_value(key, f.contents(), *f.types)
    q = gguf.GGMLQuantizationType
    for t in model.tensors:
        guard()
        layer = t.name.split(".")[1] if t.name.startswith("blk.") else None
        tail = layer is not None and int(layer) >= first
        # v1.1 starts from the published mixed-precision decoder. Requantizing
        # its frozen Q5_0 blocks would introduce another lossy round trip.
        if (
            (applications and t.name not in targets)
            or t.tensor_type == q.F32
            or t.name == "token_embd.weight"
            or tail
            and t.name not in targets
        ):
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            continue
        if t.tensor_type != q.Q8_0:
            raise ValueError("Unexpected matrix precision")
        matrix = gguf.dequantize(t.data, t.tensor_type)
        if t.name in targets:
            a, b = (updates.pop(t.name + ".lora_" + side) for side in "ab")
            if a.shape[0] != RANK:
                raise ValueError("Unexpected rank")
            matrix = merged_matrix(matrix, a, b, 2.0)
        if not np.isfinite(matrix).all():
            raise ValueError("Nonfinite weights")
        # Retain the tied input/output and all recently trained blocks at Q8_0.
        kind = q.Q8_0 if tail else q.Q5_0
        writer.add_tensor(t.name, gguf.quantize(matrix, kind), raw_dtype=kind)
    if updates:
        raise ValueError("Unused factors")
    return writer


def write_stream(writer, stream):
    """Write a single GGUF to a file or buffer; NumPy tofile requires a real fd."""
    import gguf

    if (
        stream.tell()
        or len(writer.tensors) != 1
        or writer.state != gguf.WriterState.NO_FILE
    ):
        raise ValueError("Expected an empty stream and one fresh writer")
    writer.fout = [stream]
    writer.state = gguf.WriterState.EMPTY
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    writer.write_padding(stream, stream.tell())
    for item in writer.tensors[0].values():
        if item.tensor.nbytes != item.nbytes:
            raise ValueError("Unexpected tensor size")
        stream.write(memoryview(item.tensor).cast("B"))
        writer.write_padding(stream, item.nbytes)
    stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "pilot", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    if shutil.disk_usage(args.output.parent).free < 26 << 30:
        raise RuntimeError("Need 26 GiB before writing the merged file")
    merged = assemble(args.base, args.pilot)
    with args.output.open("xb") as dest:
        write_stream(merged, dest)
    print(args.output, sha256(args.output))
