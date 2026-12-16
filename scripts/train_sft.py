#!/usr/bin/env python3
"""Supervised fine-tuning (SFT) of a pretrained autocomplete model (~54M params).

Loads a pretrained base model checkpoint and fine-tunes it on individual
prompt examples (not concatenated windows). Each example is:

    [BOS] + prompt_tokens + [EOS]

This teaches the model the complete start -> generate -> stop pattern,
so it produces one clean prompt sentence and emits EOS when done.

Loss is computed on all tokens (including EOS) — no masking needed.

Defaults: batch_size=12, grad_accum=3 (effective=36), Muon LR=3e-6, AdamW LR=6e-7.

Usage:
    python scripts/train_sft.py
    python scripts/train_sft.py --base-model autocomplete_model/best_model.pth
    python scripts/train_sft.py --epochs 10 --muon-lr 1e-6
"""

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config  # noqa: E402
from src.model.gpt import ModernGPTLanguageModel  # noqa: E402
from src.tokenizer_hf import HFTokenizer  # noqa: E402
from src.training import create_muon_optimizer  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("sft_training.log"),
    ],
)
logger = logging.getLogger(__name__)

# --- Default Hyperparameters ---
EPOCHS = 40
BATCH_SIZE = 12
CONTEXT_SIZE = 512
GRADIENT_ACCUMULATION_STEPS = 3
MUON_LR = 3e-5
ADAMW_LR = 6e-6
MOMENTUM = 0.95
NS_STEPS = 5
WEIGHT_DECAY = 0.05
WARMUP_RATIO = 0.10
LABEL_SMOOTHING = 0.05
EARLY_STOP_PATIENCE = 8
GRAD_CLIP = 1.0
MAX_BATCHES_PER_EPOCH = 1000
EVAL_BATCHES = 100
LOG_INTERVAL = 50
SAMPLE_INTERVAL_EPOCHS = 2
CHECKPOINT_INTERVAL_EPOCHS = 2

# Default paths
DATA_DIR = PROJECT_ROOT / "data" / "tokenized_sft"
TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_autocomplete"
BASE_MODEL_PATH = PROJECT_ROOT / "autocomplete_model" / "best_model.pth"
OUTPUT_DIR = PROJECT_ROOT / "sft_model"

SAMPLE_PROMPTS = [
    "Write a",
    "Create a function",
    "Implement",
    "You are given",
]


class SFTDataset:
    """Dataset for per-example prompt training with padding."""

    def __init__(self, data_path: Path, context_size: int):
        data = torch.load(data_path, weights_only=False)
        self.tokens_list = data["tokens"]
        self.context_size = context_size
        self.pad_token_id = 0

    def __len__(self) -> int:
        return len(self.tokens_list)

    def get_batch(self, batch_size: int, device: str) -> tuple:
        """Get a random batch of padded sequences.

        Returns (x, y, pad_mask) where:
            x: input tokens (all but last)
            y: target tokens (all but first)
            pad_mask: 1 for real tokens, 0 for padding (used to exclude padding from loss)
        """
        indices = torch.randint(len(self.tokens_list), (batch_size,))

        batch_tokens = []
        batch_pad_mask = []

        for idx in indices:
            tokens = self.tokens_list[idx]

            # Truncate if too long
            if len(tokens) > self.context_size + 1:
                tokens = tokens[: self.context_size + 1]

            # Build pad mask (1 for real tokens, 0 for padding)
            real_len = len(tokens)
            pad_len = self.context_size + 1 - real_len

            if pad_len > 0:
                tokens = tokens + [self.pad_token_id] * pad_len

            # Mask: 1 for real target positions, 0 for padding
            # Shifted by 1 to align with targets (y = tokens[1:])
            pad_mask = [1] * (real_len - 1) + [0] * pad_len

            batch_tokens.append(tokens)
            batch_pad_mask.append(pad_mask)

        tokens_tensor = torch.tensor(batch_tokens, dtype=torch.long)
        mask_tensor = torch.tensor(batch_pad_mask, dtype=torch.float)

        x = tokens_tensor[:, :-1].to(device)
        y = tokens_tensor[:, 1:].to(device)
        pad_mask = mask_tensor.to(device)

        return x, y, pad_mask


def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pad_mask: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Compute cross-entropy loss, excluding padding tokens."""
    logits_flat = logits.view(-1, logits.size(-1))
    targets_flat = targets.view(-1)
    mask_flat = pad_mask.view(-1)

    loss_per_token = F.cross_entropy(
        logits_flat, targets_flat, reduction="none", label_smoothing=label_smoothing
    )
    masked_loss = loss_per_token * mask_flat

    num_real = mask_flat.sum()
    if num_real > 0:
        return masked_loss.sum() / num_real
    return masked_loss.sum()


def get_lr_with_warmup_cosine(
    step: int,
    warmup_steps: int,
    total_steps: int,
    max_lr: float,
    min_lr_ratio: float = 0.1,
) -> float:
    """Learning rate with linear warmup and cosine decay."""
    if step < warmup_steps:
        return max_lr * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    min_lr = max_lr * min_lr_ratio
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def detect_device() -> str:
    """Auto-detect the best available compute device."""
    if torch.cuda.is_available():
        logger.info(f"Using GPU: {torch.cuda.get_device_name()}")
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        logger.info("Using Apple Metal Performance Shaders")
        return "mps"
    logger.info("Using CPU")
    return "cpu"


def load_base_model(
    config: Config, checkpoint_path: Path, device: str
) -> ModernGPTLanguageModel:
    """Load a pretrained base model from checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Base model not found: {checkpoint_path}")

    logger.info(f"Loading base model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if "config" in checkpoint:
        base_config = checkpoint["config"]
        logger.info(
            f"Base model: n_embd={base_config.get('n_embd')}, "
            f"n_layer={base_config.get('n_layer')}, "
            f"n_head={base_config.get('n_head')}"
        )

    if "vocab_size" in checkpoint:
        config.vocab_size = checkpoint["vocab_size"]
        logger.info(f"Using vocab_size from checkpoint: {config.vocab_size}")

    model = ModernGPTLanguageModel(config)

    state_dict = checkpoint.get("model_state_dict", checkpoint)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    if missing:
        logger.warning(f"Missing keys: {len(missing)}")
    if unexpected:
        logger.warning(f"Unexpected keys: {len(unexpected)}")

    model = model.to(device)

    base_val_loss = checkpoint.get("val_loss", "N/A")
    base_epoch = checkpoint.get("epoch", "N/A")
    logger.info(f"Base model loaded (epoch {base_epoch}, val_loss {base_val_loss})")

    return model


@torch.no_grad()
def evaluate(
    model,
    dataset: SFTDataset,
    batch_size: int,
    device: str,
    num_batches: int,
    label_smoothing: float = 0.0,
) -> float:
    """Evaluate model on validation set."""
    model.eval()
    total_loss = 0.0

    for _ in range(num_batches):
        x, y, pad_mask = dataset.get_batch(batch_size, device)
        logits, _ = model(x, y)
        loss = compute_loss(logits, y, pad_mask, label_smoothing=label_smoothing)
        total_loss += loss.item()

    model.train()
    return total_loss / num_batches


@torch.no_grad()
def generate_samples(
    model, tokenizer: HFTokenizer, device: str, prompts: list[str]
) -> None:
    """Generate sample prompt completions for monitoring."""
    model.eval()
    for prompt_text in prompts:
        tokens = tokenizer.encode(prompt_text)
        input_ids = torch.tensor(
            [tokenizer.BOS_TOKEN_ID] + tokens, dtype=torch.long, device=device
        ).unsqueeze(0)

        output = model.generate(
            input_ids,
            max_new_tokens=200,
            temperature=0.7,
            top_k=50,
        )

        generated = output[0].tolist()
        new_tokens = generated[len(tokens) + 1 :]
        eos_id = tokenizer.EOS_TOKEN_ID

        if eos_id in new_tokens:
            stop = "EOS"
            eos_pos = new_tokens.index(eos_id)
            generated = generated[: len(tokens) + 1 + eos_pos]
        else:
            stop = "MAX"

        decoded = tokenizer.decode(generated, skip_special_tokens=True)
        logger.info(f'  "{prompt_text}" -> {decoded}  [{stop}]')
    model.train()


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Supervised fine-tuning of a pretrained autocomplete model"
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=str(BASE_MODEL_PATH),
        help="Path to pretrained base model checkpoint",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(DATA_DIR),
        help="Path to pretokenized SFT data",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=str(TOKENIZER_PATH),
        help="Path to tokenizer",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(OUTPUT_DIR),
        help="Output directory for SFT model",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--muon-lr", type=float, default=MUON_LR)
    parser.add_argument("--adamw-lr", type=float, default=ADAMW_LR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_dir = Path(args.data_dir)
    tokenizer_path = Path(args.tokenizer)
    base_model_path = Path(args.base_model)
    output_dir = Path(args.output_dir)

    logger.info("=" * 60)
    logger.info("Supervised Fine-Tuning (SFT) — Prompt Completion")
    logger.info("=" * 60)

    device = detect_device()

    # Load tokenizer
    if not tokenizer_path.exists():
        logger.error(f"Tokenizer not found at {tokenizer_path}")
        sys.exit(1)

    tokenizer = HFTokenizer(str(tokenizer_path))
    vocab_size = tokenizer.vocab_size
    logger.info(f"Vocabulary size: {vocab_size}")

    # Load data
    if not (data_dir / "train.pt").exists():
        logger.error(f"SFT data not found at {data_dir}")
        logger.error("Run pretokenize_sft.py first.")
        sys.exit(1)

    logger.info(f"Loading SFT data from {data_dir}...")
    train_dataset = SFTDataset(data_dir / "train.pt", CONTEXT_SIZE)
    val_dataset = SFTDataset(data_dir / "val.pt", CONTEXT_SIZE)
    logger.info(f"Train: {len(train_dataset):,} examples")
    logger.info(f"Val: {len(val_dataset):,} examples")

    # Create config and load base model
    config = Config.sft_preset(device=device)
    config.seed_everything()
    model = load_base_model(config, base_model_path, device)

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params:,}")

    # Create optimizer
    logger.info("Creating Muon optimizer...")
    optimizer = create_muon_optimizer(
        model,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        ns_steps=NS_STEPS,
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Training setup
    num_batches_per_epoch = min(
        len(train_dataset) // args.batch_size,
        MAX_BATCHES_PER_EPOCH,
    )
    total_steps = args.epochs * num_batches_per_epoch // GRADIENT_ACCUMULATION_STEPS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    global_step = 0

    logger.info("Training Configuration:")
    logger.info(f"  Epochs: {args.epochs}")
    logger.info(f"  Batch size: {args.batch_size}")
    logger.info(f"  Context size: {CONTEXT_SIZE}")
    logger.info(f"  Gradient accumulation: {GRADIENT_ACCUMULATION_STEPS}")
    logger.info(
        f"  Effective batch size: {args.batch_size * GRADIENT_ACCUMULATION_STEPS}"
    )
    logger.info(f"  Batches per epoch: {num_batches_per_epoch}")
    logger.info(f"  Total optimizer steps: {total_steps}")
    logger.info(f"  Warmup steps: {warmup_steps}")
    logger.info(f"  Muon LR: {args.muon_lr}, AdamW LR: {args.adamw_lr}")
    logger.info(f"  Gradient clipping: {GRAD_CLIP}")
    logger.info(f"  Base model: {base_model_path}")

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    train_start_time = time.time()

    for epoch in range(args.epochs):
        epoch_start = time.time()
        model.train()

        total_train_loss = 0.0
        optimizer.zero_grad()

        for batch_idx in range(num_batches_per_epoch):
            x, y, pad_mask = train_dataset.get_batch(args.batch_size, device)

            logits, _ = model(x, y)
            loss = compute_loss(logits, y, pad_mask, label_smoothing=LABEL_SMOOTHING)
            scaled_loss = loss / GRADIENT_ACCUMULATION_STEPS
            scaled_loss.backward()

            total_train_loss += loss.item()

            if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

                muon_lr = get_lr_with_warmup_cosine(
                    global_step, warmup_steps, total_steps, args.muon_lr
                )
                adamw_lr = get_lr_with_warmup_cosine(
                    global_step, warmup_steps, total_steps, args.adamw_lr
                )
                optimizer.lr = muon_lr
                optimizer.adamw_lr = adamw_lr

                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

            if (batch_idx + 1) % LOG_INTERVAL == 0:
                avg_loss = total_train_loss / (batch_idx + 1)
                ppl = math.exp(min(avg_loss, 20))
                current_lr = get_lr_with_warmup_cosine(
                    global_step, warmup_steps, total_steps, args.muon_lr
                )
                logger.info(
                    f"  Epoch {epoch + 1}/{args.epochs} | "
                    f"Batch {batch_idx + 1}/{num_batches_per_epoch} | "
                    f"Loss: {avg_loss:.4f} | PPL: {ppl:.1f} | "
                    f"LR: {current_lr:.2e}"
                )

        avg_train_loss = total_train_loss / num_batches_per_epoch
        train_ppl = math.exp(min(avg_train_loss, 20))

        # Validation
        val_loss = evaluate(
            model, val_dataset, args.batch_size, device, EVAL_BATCHES, LABEL_SMOOTHING
        )
        val_ppl = math.exp(min(val_loss, 20))

        epoch_time = time.time() - epoch_start

        logger.info(
            f"Epoch {epoch + 1:2d}/{args.epochs} | "
            f"Train Loss: {avg_train_loss:.4f} (PPL {train_ppl:.1f}) | "
            f"Val Loss: {val_loss:.4f} (PPL {val_ppl:.1f}) | "
            f"Time: {epoch_time:.1f}s"
        )

        # Generate samples periodically
        if (epoch + 1) % SAMPLE_INTERVAL_EPOCHS == 0 or epoch == 0:
            logger.info("Sample completions:")
            generate_samples(model, tokenizer, device, SAMPLE_PROMPTS)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
                    "config": config.to_dict(),
                    "vocab_size": vocab_size,
                    "base_model": str(base_model_path),
                },
                output_dir / "best_model.pth",
            )
            logger.info(f"  New best model! Val PPL: {val_ppl:.1f}")
        else:
            epochs_without_improvement += 1
            logger.info(f"  No improvement for {epochs_without_improvement} epoch(s)")

            if epochs_without_improvement >= EARLY_STOP_PATIENCE:
                logger.info("  Early stopping triggered!")
                break

        # Periodic checkpoint
        if (epoch + 1) % CHECKPOINT_INTERVAL_EPOCHS == 0:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
                    "config": config.to_dict(),
                    "vocab_size": vocab_size,
                    "base_model": str(base_model_path),
                },
                output_dir / f"checkpoint_epoch_{epoch + 1}.pth",
            )

    # Training complete
    total_time = time.time() - train_start_time
    best_ppl = math.exp(min(best_val_loss, 20))

    logger.info("=" * 60)
    logger.info(f"SFT complete in {total_time / 60:.1f} minutes")
    logger.info(f"Best validation loss: {best_val_loss:.4f} (PPL {best_ppl:.1f})")
    logger.info("=" * 60)

    # Final sample generation with best model
    logger.info("Final sample completions (best model):")
    best_state = torch.load(output_dir / "best_model.pth", weights_only=False)
    model.load_state_dict(best_state["model_state_dict"])
    generate_samples(model, tokenizer, device, SAMPLE_PROMPTS)

    # Save metrics
    metrics = {
        "best_val_loss": best_val_loss,
        "best_val_ppl": best_ppl,
        "total_epochs": epoch + 1,
        "training_time_minutes": total_time / 60,
        "total_params": total_params,
        "vocab_size": vocab_size,
        "base_model": str(base_model_path),
        "hyperparameters": {
            "batch_size": args.batch_size,
            "gradient_accumulation": GRADIENT_ACCUMULATION_STEPS,
            "muon_lr": args.muon_lr,
            "adamw_lr": args.adamw_lr,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "warmup_ratio": WARMUP_RATIO,
            "label_smoothing": LABEL_SMOOTHING,
        },
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Model saved to {output_dir}")


if __name__ == "__main__":
    main()
