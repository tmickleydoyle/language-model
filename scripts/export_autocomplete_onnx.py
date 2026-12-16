#!/usr/bin/env python3
"""Export an autocomplete model to ONNX for running in a browser.

Full recomputation, no KV cache: the models are small enough that
full-sequence forward passes are fast on WebGPU.

Outputs:
  - model.onnx (full precision)
  - model_quantized.onnx (INT8 dynamic quantization)
  - metadata.json (model shape and generation defaults, for whatever runs it)

Usage:
  python scripts/export_autocomplete_onnx.py
  python scripts/export_autocomplete_onnx.py --checkpoint autocomplete_model_small/best_model.pth
"""

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.config import Config
from language_model.model.gpt import GPTLanguageModel
from language_model.tokenizer_hf import HFTokenizer
from scripts.paths import AUTOCOMPLETE_TOKENIZER

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Must be the tokenizer the model was trained with (see pretokenize_autocomplete.py).
TOKENIZER_SOURCE = AUTOCOMPLETE_TOKENIZER

DEFAULT_CHECKPOINT = PROJECT_ROOT / "autocomplete_model" / "best_model.pth"
DEFAULT_OUTPUT = PROJECT_ROOT / "onnx_export" / "autocomplete"

GENERATION_DEFAULTS = {
    "max_new_tokens": 15,
    "temperature": 0.2,
    "top_k": 5,
    "stop_tokens": ["<eos>"],
}


class AutocompleteONNXWrapper(nn.Module):
    """Wraps the model to return only logits (no loss) for ONNX export."""

    def __init__(self, model: GPTLanguageModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(input_ids, targets=None)
        return logits


def build_metadata(
    config: Config, vocab_size: int, max_length: int, tokenizer: str | None
) -> dict:
    """Build metadata dict for the exported model."""
    return {
        "model_type": "autocomplete",
        # Fingerprint of the tokenizer the model was trained with
        "tokenizer": tokenizer,
        "vocab_size": vocab_size,
        "max_length": max_length,
        "n_embd": config.n_embd,
        "n_head": config.n_head,
        "n_layer": config.n_layer,
        "generation_defaults": GENERATION_DEFAULTS,
        "special_tokens": {
            "pad": 0,
            "unk": 1,
            "bos": 2,
            "eos": 3,
        },
    }


def export_to_onnx(
    checkpoint_path: Path,
    output_dir: Path,
    quantize: bool = True,
    max_length: int | None = None,
) -> Path:
    """Export model to ONNX format with optional INT8 quantization."""
    logger.info(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    config_dict = checkpoint["config"]
    vocab_size = checkpoint["vocab_size"]

    logger.info(f"Vocab size: {vocab_size}")

    config = Config.from_dict(config_dict)
    config.seed_everything()
    config.device = "cpu"

    # Trace at the checkpoint's own context length
    if max_length is None:
        max_length = config.block_size
    elif max_length > config.block_size:
        raise ValueError(
            f"--max-length {max_length} exceeds the checkpoint's block_size "
            f"({config.block_size})"
        )
    logger.info(f"Tracing at sequence length: {max_length}")

    model = GPTLanguageModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])

    model.eval()
    model.to("cpu")

    # Wrap model to output only logits
    wrapper = AutocompleteONNXWrapper(model)
    wrapper.eval()

    logger.info("Model loaded")

    # Dummy input
    dummy_input = torch.randint(0, vocab_size, (1, max_length), dtype=torch.long)

    # Export
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = output_dir / "model.onnx"

    logger.info(f"Exporting to ONNX: {onnx_path}")
    torch.onnx.export(
        wrapper,
        (dummy_input,),
        str(onnx_path),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size", 1: "sequence_length"},
        },
        opset_version=14,
        do_constant_folding=True,
        # The TorchScript exporter: the newer one needs onnxscript and does not
        # take dynamic_axes.
        dynamo=False,
    )

    original_size = onnx_path.stat().st_size / (1024 * 1024)
    logger.info(f"ONNX model exported: {onnx_path} ({original_size:.2f} MB)")

    # Quantize
    if quantize:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantized_path = output_dir / "model_quantized.onnx"
            logger.info(f"Quantizing model to: {quantized_path}")

            quantize_dynamic(
                str(onnx_path),
                str(quantized_path),
                weight_type=QuantType.QUInt8,
            )

            quantized_size = quantized_path.stat().st_size / (1024 * 1024)
            logger.info(f"Original size: {original_size:.2f} MB")
            logger.info(f"Quantized size: {quantized_size:.2f} MB")
            logger.info(f"Compression ratio: {original_size / quantized_size:.2f}x")

        except ImportError:
            logger.warning("onnxruntime not installed, skipping quantization")
            logger.warning("Install with: pip install onnxruntime")

    # Save metadata
    metadata = build_metadata(
        config, vocab_size, max_length, checkpoint.get("tokenizer")
    )
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Metadata saved to: {metadata_path}")
    logger.info("Export complete!")

    return onnx_path


def copy_to(output_dir: Path, target_dir: Path, tokenizer_dir: Path) -> None:
    """Copy the exported model and its tokenizer into another directory."""
    with open(output_dir / "metadata.json") as f:
        expected = json.load(f).get("tokenizer")
    HFTokenizer(tokenizer_dir).check_fingerprint(expected, "The exported model")
    target_dir.mkdir(parents=True, exist_ok=True)
    files = [
        output_dir / name
        for name in ("model.onnx", "model_quantized.onnx", "metadata.json")
    ]
    files.append(tokenizer_dir / "tokenizer.json")
    for source in files:
        if source.exists():
            shutil.copy2(source, target_dir / source.name)
            logger.info(f"  Copied {source.name} to {target_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export an autocomplete model to ONNX")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--no-quantize", action="store_true", help="Skip quantization")
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Maximum sequence length (default: the checkpoint's own block_size)",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=TOKENIZER_SOURCE,
        help="Tokenizer the model was trained with (only used by --copy-to)",
    )
    parser.add_argument(
        "--copy-to",
        type=Path,
        default=None,
        metavar="DIR",
        help="Also copy the exported files and the tokenizer into this directory",
    )
    args = parser.parse_args()

    if not args.checkpoint.exists():
        logger.error(f"Checkpoint not found: {args.checkpoint}")
        logger.error("Train the model first with: python scripts/train_autocomplete.py")
        sys.exit(1)

    export_to_onnx(
        checkpoint_path=args.checkpoint,
        output_dir=args.output,
        quantize=not args.no_quantize,
        max_length=args.max_length,
    )

    if args.copy_to:
        copy_to(args.output, args.copy_to, args.tokenizer)


if __name__ == "__main__":
    main()
