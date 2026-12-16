#!/usr/bin/env python3
"""Export trained code classifier to ONNX format for web deployment.

Exports the model with optional quantization for smaller file size.
Handles complex-number RoPE by converting to real-valued operations.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config
from src.model.classification import create_classification_model

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class RoPEONNXCompatible(nn.Module):
    """ONNX-compatible RoPE using only real-valued operations."""

    def __init__(self, original_rope):
        super().__init__()
        self.dim = original_rope.dim
        self.max_seq_len = original_rope.max_seq_len
        self.base = original_rope.base

        # Precompute cos and sin instead of complex exponentials
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        t = torch.arange(self.max_seq_len).float()
        freqs = torch.outer(t, inv_freq)

        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(self, x: torch.Tensor, seq_len=None) -> torch.Tensor:
        if seq_len is None:
            seq_len = x.shape[-2]

        cos = self.cos_cached[:seq_len]
        sin = self.sin_cached[:seq_len]

        # Split x into even and odd indices
        x_reshape = x.reshape(*x.shape[:-1], -1, 2)
        x_even = x_reshape[..., 0]
        x_odd = x_reshape[..., 1]

        # Apply rotation using real operations:
        # (a + bi) * (cos + i*sin) = (a*cos - b*sin) + i*(a*sin + b*cos)
        x_even_rot = x_even * cos - x_odd * sin
        x_odd_rot = x_even * sin + x_odd * cos

        # Interleave back
        result = torch.stack([x_even_rot, x_odd_rot], dim=-1)
        return result.reshape(*x.shape)


def patch_rope_for_onnx(model):
    """Replace all RoPE modules with ONNX-compatible versions."""
    from src.model.gpt import RotaryPositionalEmbedding

    def replace_rope(module):
        for name, child in module.named_children():
            if isinstance(child, RotaryPositionalEmbedding):
                setattr(module, name, RoPEONNXCompatible(child))
            else:
                replace_rope(child)

    replace_rope(model)
    return model


def export_to_onnx(
    checkpoint_path: Path,
    output_path: Path,
    quantize: bool = True,
    max_length: int = 512
):
    """Export model to ONNX format."""
    logger.info(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    config_dict = checkpoint['config']
    num_classes = checkpoint['num_classes']
    label_map = checkpoint['label_map']

    logger.info(f"Number of classes: {num_classes}")

    config = Config.from_dict(config_dict)
    config.seed_everything()
    config.device = 'cpu'

    model = create_classification_model(
        config,
        num_classes=num_classes,
        pooling_strategy='mean'
    )
    # Filter out non-model keys like class_weights
    state_dict = {k: v for k, v in checkpoint['model_state_dict'].items()
                  if k != 'class_weights'}
    model.load_state_dict(state_dict)

    # Patch RoPE for ONNX compatibility
    logger.info("Patching RoPE modules for ONNX compatibility...")
    model = patch_rope_for_onnx(model)

    model.eval()
    model.to('cpu')

    logger.info("Model loaded and patched successfully")

    dummy_input = torch.randint(0, config.vocab_size, (1, max_length), dtype=torch.long)
    dummy_mask = torch.ones(1, max_length, dtype=torch.long)

    onnx_path = output_path.with_suffix('.onnx')
    logger.info(f"Exporting to ONNX: {onnx_path}")

    torch.onnx.export(
        model,
        (dummy_input, dummy_mask),
        str(onnx_path),
        input_names=['input_ids', 'attention_mask'],
        output_names=['logits'],
        dynamic_axes={
            'input_ids': {0: 'batch_size', 1: 'sequence_length'},
            'attention_mask': {0: 'batch_size', 1: 'sequence_length'},
            'logits': {0: 'batch_size'}
        },
        opset_version=14,
        do_constant_folding=True,
    )

    logger.info(f"ONNX model exported: {onnx_path}")

    if quantize:
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType

            quantized_path = output_path.parent / f"{output_path.stem}_quantized.onnx"
            logger.info(f"Quantizing model to: {quantized_path}")

            quantize_dynamic(
                str(onnx_path),
                str(quantized_path),
                weight_type=QuantType.QUInt8
            )

            original_size = onnx_path.stat().st_size / (1024 * 1024)
            quantized_size = quantized_path.stat().st_size / (1024 * 1024)

            logger.info(f"Original size: {original_size:.2f} MB")
            logger.info(f"Quantized size: {quantized_size:.2f} MB")
            logger.info(f"Compression ratio: {original_size / quantized_size:.2f}x")

        except ImportError:
            logger.warning("onnxruntime not installed, skipping quantization")
            logger.warning("Install with: pip install onnxruntime")

    metadata_path = output_path.parent / "model_metadata.json"
    metadata = {
        'num_classes': num_classes,
        'label_map': label_map,
        'id_to_label': {v: k for k, v in label_map.items()},
        'max_length': max_length,
        'vocab_size': config.vocab_size,
    }

    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Metadata saved to: {metadata_path}")
    logger.info("Export complete!")

    return onnx_path


def main():
    parser = argparse.ArgumentParser(description='Export code classifier to ONNX')
    parser.add_argument(
        '--checkpoint',
        type=Path,
        default=PROJECT_ROOT / 'code_classifier_model' / 'best_model.pth',
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=PROJECT_ROOT / 'onnx_export' / 'code_classifier',
        help='Output path (without extension)'
    )
    parser.add_argument(
        '--no-quantize',
        action='store_true',
        help='Skip quantization'
    )
    parser.add_argument(
        '--max-length',
        type=int,
        default=512,
        help='Maximum sequence length'
    )

    args = parser.parse_args()

    if not args.checkpoint.exists():
        logger.error(f"Checkpoint not found: {args.checkpoint}")
        logger.error("Train the model first with: python scripts/train_code_classifier.py")
        sys.exit(1)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    export_to_onnx(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        quantize=not args.no_quantize,
        max_length=args.max_length
    )


if __name__ == '__main__':
    main()
