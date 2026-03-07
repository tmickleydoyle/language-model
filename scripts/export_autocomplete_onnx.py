#!/usr/bin/env python3
"""Export autocomplete or SFT model to ONNX format for deployment.

V1 approach: full recomputation (no KV cache). The models are small enough
that full-sequence forward passes are fast on WebGPU.

Outputs:
  - model.onnx (full precision)
  - model_quantized.onnx (INT8 dynamic quantization)
  - metadata.json (model config for JS runtime)

Usage:
  # Export autocomplete model (default)
  python scripts/export_autocomplete_onnx.py

  # Export SFT model
  python scripts/export_autocomplete_onnx.py --sft

  # Export SFT model and copy to knowmatic-cli
  python scripts/export_autocomplete_onnx.py --sft --copy-to-knowmatic-cli
"""

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config  # noqa: E402
from src.model.gpt import (  # noqa: E402
    GatedDeltaNetAttention,
    ModernGPTLanguageModel,
    RotaryPositionalEmbedding,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

BROWSER_MODELS_DIR = Path.home() / "Repos" / "browser-models"
BROWSER_MODEL_OUTPUT = BROWSER_MODELS_DIR / "models" / "autocomplete"
BROWSER_TOKENIZER_OUTPUT = BROWSER_MODELS_DIR / "tokenizer_autocomplete"
TOKENIZER_SOURCE = PROJECT_ROOT / "models" / "tokenizer_autocomplete"

KNOWMATIC_CLI_DIR = Path.home() / "Repos" / "knowmatic-cli"
KNOWMATIC_MODEL_OUTPUT = KNOWMATIC_CLI_DIR / "models" / "sft"
KNOWMATIC_TOKENIZER_OUTPUT = KNOWMATIC_CLI_DIR / "models" / "tokenizer"

# Model-type-specific defaults
MODEL_DEFAULTS = {
    "autocomplete": {
        "checkpoint": PROJECT_ROOT / "autocomplete_model" / "best_model.pth",
        "output": PROJECT_ROOT / "onnx_export" / "autocomplete",
        "generation_defaults": {
            "max_new_tokens": 15,
            "temperature": 0.2,
            "top_k": 5,
            "stop_tokens": ["<eos>"],
        },
    },
    "sft": {
        "checkpoint": PROJECT_ROOT / "sft_model" / "best_model.pth",
        "output": PROJECT_ROOT / "onnx_export" / "sft",
        "generation_defaults": {
            "max_new_tokens": 100,
            "temperature": 0.7,
            "top_k": 50,
            "stop_tokens": ["<eos>"],
        },
    },
}


class RoPEONNXCompatible(nn.Module):
    """ONNX-compatible RoPE using only real-valued operations.

    ONNX does not support complex number operations, so we pre-compute
    cos/sin values and apply rotation using real-valued math.
    """

    def __init__(self, original_rope: RotaryPositionalEmbedding) -> None:
        super().__init__()
        self.dim = original_rope.dim
        self.max_seq_len = original_rope.max_seq_len
        self.base = original_rope.base

        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.dim, 2).float() / self.dim)
        )
        t = torch.arange(self.max_seq_len).float()
        freqs = torch.outer(t, inv_freq)

        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor, seq_len=None) -> torch.Tensor:
        if seq_len is None:
            seq_len = x.shape[-2]

        cos = self.cos_cached[:seq_len]
        sin = self.sin_cached[:seq_len]

        # Split into even/odd pairs and apply rotation
        x_reshape = x.reshape(*x.shape[:-1], -1, 2)
        x_even = x_reshape[..., 0]
        x_odd = x_reshape[..., 1]

        x_even_rot = x_even * cos - x_odd * sin
        x_odd_rot = x_even * sin + x_odd * cos

        result = torch.stack([x_even_rot, x_odd_rot], dim=-1)
        return result.reshape(*x.shape)


def patch_rope_for_onnx(model: nn.Module) -> nn.Module:
    """Replace all RoPE modules with ONNX-compatible versions."""

    def replace_rope(module: nn.Module) -> None:
        for name, child in module.named_children():
            if isinstance(child, RotaryPositionalEmbedding):
                setattr(module, name, RoPEONNXCompatible(child))
            else:
                replace_rope(child)

    replace_rope(model)
    return model


def patch_deltanet_for_onnx(model: nn.Module) -> nn.Module:
    """Enable ONNX-compatible parallel forward in all DeltaNet layers."""
    for module in model.modules():
        if isinstance(module, GatedDeltaNetAttention):
            module._onnx_mode = True
    return model


class AutocompleteONNXWrapper(nn.Module):
    """Wraps the model to return only logits (no loss) for ONNX export."""

    def __init__(self, model: ModernGPTLanguageModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(input_ids, targets=None)
        return logits


def build_metadata(
    config: Config, vocab_size: int, max_length: int, model_type: str = "autocomplete"
) -> dict:
    """Build metadata dict for the exported model."""
    defaults = MODEL_DEFAULTS[model_type]
    return {
        "model_type": model_type,
        "vocab_size": vocab_size,
        "max_length": max_length,
        "n_embd": config.n_embd,
        "n_head": config.n_head,
        "n_layer": config.n_layer,
        "generation_defaults": defaults["generation_defaults"],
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
    max_length: int = 512,
    model_type: str = "autocomplete",
) -> Path:
    """Export model to ONNX format with optional INT8 quantization."""
    logger.info(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    config_dict = checkpoint["config"]
    vocab_size = checkpoint["vocab_size"]

    logger.info(f"Vocab size: {vocab_size}")

    config = Config(**config_dict)
    config.device = "cpu"

    model = ModernGPTLanguageModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Patch RoPE for ONNX compatibility
    logger.info("Patching RoPE modules for ONNX compatibility...")
    model = patch_rope_for_onnx(model)

    # Patch DeltaNet for ONNX compatibility (parallel formulation)
    logger.info("Patching DeltaNet modules for ONNX compatibility...")
    model = patch_deltanet_for_onnx(model)

    model.eval()
    model.to("cpu")

    # Wrap model to output only logits
    wrapper = AutocompleteONNXWrapper(model)
    wrapper.eval()

    logger.info("Model loaded and patched successfully")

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
    metadata = build_metadata(config, vocab_size, max_length, model_type)
    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Metadata saved to: {metadata_path}")
    logger.info("Export complete!")

    return onnx_path


def copy_to_browser_models(output_dir: Path) -> None:
    """Copy exported artifacts to the browser-models repository."""
    if not BROWSER_MODELS_DIR.exists():
        logger.warning(f"browser-models repo not found at {BROWSER_MODELS_DIR}")
        logger.warning("Skipping copy to browser-models.")
        return

    # Copy model files
    BROWSER_MODEL_OUTPUT.mkdir(parents=True, exist_ok=True)
    for filename in ["model.onnx", "model_quantized.onnx", "metadata.json"]:
        src = output_dir / filename
        if src.exists():
            dst = BROWSER_MODEL_OUTPUT / filename
            shutil.copy2(str(src), str(dst))
            logger.info(f"  Copied {filename} to {dst}")

    # Copy tokenizer
    if TOKENIZER_SOURCE.exists():
        BROWSER_TOKENIZER_OUTPUT.mkdir(parents=True, exist_ok=True)
        tokenizer_file = TOKENIZER_SOURCE / "tokenizer.json"
        if tokenizer_file.exists():
            dst = BROWSER_TOKENIZER_OUTPUT / "tokenizer.json"
            shutil.copy2(str(tokenizer_file), str(dst))
            logger.info(f"  Copied tokenizer.json to {dst}")

    logger.info(f"Artifacts copied to {BROWSER_MODELS_DIR}")


def copy_to_knowmatic_cli(output_dir: Path) -> None:
    """Copy exported SFT artifacts to the knowmatic-cli repository."""
    if not KNOWMATIC_CLI_DIR.exists():
        logger.warning(f"knowmatic-cli repo not found at {KNOWMATIC_CLI_DIR}")
        logger.warning("Skipping copy to knowmatic-cli.")
        return

    # Copy model files
    KNOWMATIC_MODEL_OUTPUT.mkdir(parents=True, exist_ok=True)
    for filename in ["model.onnx", "model_quantized.onnx"]:
        src = output_dir / filename
        if src.exists():
            dst = KNOWMATIC_MODEL_OUTPUT / filename
            shutil.copy2(str(src), str(dst))
            logger.info(f"  Copied {filename} to {dst}")

    # Copy metadata as sft_metadata.json
    metadata_src = output_dir / "metadata.json"
    if metadata_src.exists():
        dst = KNOWMATIC_MODEL_OUTPUT / "sft_metadata.json"
        shutil.copy2(str(metadata_src), str(dst))
        logger.info(f"  Copied metadata.json to {dst}")

    # Copy tokenizer
    tokenizer_file = TOKENIZER_SOURCE / "tokenizer.json"
    if tokenizer_file.exists():
        KNOWMATIC_TOKENIZER_OUTPUT.mkdir(parents=True, exist_ok=True)
        dst = KNOWMATIC_TOKENIZER_OUTPUT / "tokenizer_autocomplete.json"
        shutil.copy2(str(tokenizer_file), str(dst))
        logger.info(f"  Copied tokenizer.json to {dst}")

    logger.info(f"SFT artifacts copied to {KNOWMATIC_CLI_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument(
        "--sft",
        action="store_true",
        help="Export SFT model instead of autocomplete model",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to model checkpoint (auto-set based on --sft)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (auto-set based on --sft)",
    )
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="Skip quantization",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=2048,
        help="Maximum sequence length",
    )
    parser.add_argument(
        "--copy-to-browser-models",
        action="store_true",
        help="Copy artifacts to browser-models repo",
    )
    parser.add_argument(
        "--copy-to-knowmatic-cli",
        action="store_true",
        help="Copy SFT artifacts to knowmatic-cli repo",
    )

    args = parser.parse_args()

    model_type = "sft" if args.sft else "autocomplete"
    defaults = MODEL_DEFAULTS[model_type]

    checkpoint = args.checkpoint or defaults["checkpoint"]
    output_dir = args.output or defaults["output"]

    if not checkpoint.exists():
        logger.error(f"Checkpoint not found: {checkpoint}")
        if model_type == "sft":
            logger.error("Train the SFT model first with: python scripts/train_sft.py")
        else:
            logger.error(
                "Train the model first with: python scripts/train_autocomplete.py"
            )
        sys.exit(1)

    export_to_onnx(
        checkpoint_path=checkpoint,
        output_dir=output_dir,
        quantize=not args.no_quantize,
        max_length=args.max_length,
        model_type=model_type,
    )

    if args.copy_to_browser_models:
        copy_to_browser_models(output_dir)

    if args.copy_to_knowmatic_cli:
        copy_to_knowmatic_cli(output_dir)


if __name__ == "__main__":
    main()
