#!/usr/bin/env python3
"""Train a ~52M param causal LM for autocomplete on agentic coding prompts.

Uses the pre-tokenized autocomplete data to train a hybrid DeltaNet+GQA model
(512d, 8h, 12L, 2048 context) for next-token prediction. Qwen3.5-style
architecture with 3:1 DeltaNet:GQA ratio and SwiGLU FFN.
Designed for browser deployment via ONNX.

Hyperparameters:
  - Muon LR: 8e-5, AdamW LR: 1e-5
  - Batch size: 8, gradient accumulation: 8 (effective 64)
  - Warmup: 10%, cosine decay
  - Epochs: 15 with early stopping (patience=5)
  - Label smoothing: 0.05
  - Max batches per epoch: 5000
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
        logging.FileHandler("autocomplete_training.log"),
    ],
)
logger = logging.getLogger(__name__)

# --- Hyperparameters ---
EPOCHS = 15
BATCH_SIZE = 8
BLOCK_SIZE = 2048
GRADIENT_ACCUMULATION_STEPS = 8
MUON_LR = 8e-5
ADAMW_LR = 1e-5
MOMENTUM = 0.95
NS_STEPS = 5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
EARLY_STOP_PATIENCE = 5
LABEL_SMOOTHING = 0.05
GRAD_CLIP = 1.0
EVAL_BATCHES = 100
LOG_INTERVAL = 100
SAMPLE_INTERVAL_EPOCHS = 2
CHECKPOINT_INTERVAL_EPOCHS = 3

# Paths
DATA_DIR = PROJECT_ROOT / "data" / "tokenized_autocomplete"
TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_autocomplete"
OUTPUT_DIR = PROJECT_ROOT / "autocomplete_model"

SAMPLE_PROMPTS = [
    "Write a function that",
    "Refactor the",
    "Add unit tests for",
    "Fix the bug where",
]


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


class AutocompleteDataset:
    """Simple dataset for causal LM from a flat token tensor."""

    def __init__(self, tokens: torch.Tensor, block_size: int):
        self.tokens = tokens
        self.block_size = block_size

    def __len__(self) -> int:
        return max(0, len(self.tokens) - self.block_size - 1)

    def get_batch(self, batch_size: int, device: str) -> tuple:
        """Get a random batch of (input, target) pairs."""
        max_idx = len(self.tokens) - self.block_size - 1
        if max_idx <= 0:
            raise ValueError("Dataset too short for the given block_size")

        indices = torch.randint(0, max_idx, (batch_size,))

        x = torch.stack([self.tokens[i : i + self.block_size] for i in indices])
        y = torch.stack([self.tokens[i + 1 : i + self.block_size + 1] for i in indices])

        return x.to(device), y.to(device)


def compute_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Compute cross-entropy loss with optional label smoothing."""
    return F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        label_smoothing=label_smoothing,
    )


@torch.no_grad()
def evaluate(model, dataset, batch_size: int, device: str, num_batches: int) -> float:
    """Evaluate model and return average loss."""
    model.eval()
    total_loss = 0.0

    for _ in range(num_batches):
        x, y = dataset.get_batch(batch_size, device)
        logits, _ = model(x)
        loss = compute_loss(logits, y, label_smoothing=LABEL_SMOOTHING)
        total_loss += loss.item()

    model.train()
    return total_loss / num_batches


@torch.no_grad()
def generate_samples(
    model, tokenizer, device: str, prompts: list[str], max_new_tokens: int = 30
) -> None:
    """Generate sample completions for monitoring training progress."""
    model.eval()
    for prompt_text in prompts:
        tokens = tokenizer.encode(prompt_text)
        input_ids = torch.tensor(
            [tokenizer.BOS_TOKEN_ID] + tokens, dtype=torch.long, device=device
        ).unsqueeze(0)

        output = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.3,
            top_k=10,
        )

        generated = output[0].tolist()
        eos_id = tokenizer.EOS_TOKEN_ID
        if eos_id in generated:
            generated = generated[: generated.index(eos_id)]

        decoded = tokenizer.decode(generated, skip_special_tokens=True)
        logger.info(f'  Prompt: "{prompt_text}"')
        logger.info(f"  -> {decoded}")
    model.train()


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train autocomplete model")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from (default: auto-detect latest_checkpoint.pth)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("=" * 60)
    logger.info("Autocomplete Model Training")
    logger.info("=" * 60)

    device = detect_device()

    # Load tokenizer
    if not TOKENIZER_PATH.exists():
        logger.error(f"Tokenizer not found at {TOKENIZER_PATH}")
        logger.error("Run train_autocomplete_tokenizer.py first.")
        sys.exit(1)

    tokenizer = HFTokenizer(str(TOKENIZER_PATH))
    vocab_size = tokenizer.vocab_size
    logger.info(f"Vocabulary size: {vocab_size}")

    # Load data
    if not (DATA_DIR / "train.pt").exists():
        logger.error(f"Tokenized data not found at {DATA_DIR}")
        logger.error("Run pretokenize_autocomplete.py first.")
        sys.exit(1)

    logger.info(f"Loading tokenized data from {DATA_DIR}...")
    train_data = torch.load(DATA_DIR / "train.pt", weights_only=True)
    val_data = torch.load(DATA_DIR / "val.pt", weights_only=True)

    train_tokens = train_data["tokens"]
    val_tokens = val_data["tokens"]

    logger.info(f"Train tokens: {len(train_tokens):,}")
    logger.info(f"Val tokens:   {len(val_tokens):,}")

    train_dataset = AutocompleteDataset(train_tokens, BLOCK_SIZE)
    val_dataset = AutocompleteDataset(val_tokens, BLOCK_SIZE)

    # Create config and model
    config = Config.autocomplete_large_preset(device=device)
    config.vocab_size = vocab_size

    logger.info("Creating model...")
    model = ModernGPTLanguageModel(config)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params:,}")

    # Create optimizer
    logger.info("Creating Muon optimizer...")
    optimizer = create_muon_optimizer(
        model,
        muon_lr=MUON_LR,
        adamw_lr=ADAMW_LR,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        ns_steps=NS_STEPS,
    )

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Training setup
    num_batches_per_epoch = min(
        len(train_dataset) // BATCH_SIZE,
        config.max_batches_per_epoch,
    )
    total_steps = EPOCHS * num_batches_per_epoch // GRADIENT_ACCUMULATION_STEPS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    global_step = 0
    start_epoch = 0
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    # Resume from checkpoint
    resume_path = args.resume
    if resume_path is None and (OUTPUT_DIR / "latest_checkpoint.pth").exists():
        resume_path = str(OUTPUT_DIR / "latest_checkpoint.pth")

    if resume_path is not None:
        logger.info(f"Resuming from checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path, weights_only=False, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        global_step = checkpoint.get("global_step", 0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        epochs_without_improvement = checkpoint.get("epochs_without_improvement", 0)
        logger.info(
            f"  Resumed at epoch {start_epoch}, step {global_step}, "
            f"best_val_loss={best_val_loss:.4f}"
        )

    logger.info("Training Configuration:")
    logger.info(f"  Epochs: {EPOCHS}")
    logger.info(f"  Batch size: {BATCH_SIZE}")
    logger.info(f"  Block size: {BLOCK_SIZE}")
    logger.info(f"  Gradient accumulation: {GRADIENT_ACCUMULATION_STEPS}")
    logger.info(f"  Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    logger.info(f"  Batches per epoch: {num_batches_per_epoch}")
    logger.info(f"  Total optimizer steps: {total_steps}")
    logger.info(f"  Warmup steps: {warmup_steps}")
    logger.info(f"  Muon LR: {MUON_LR}, AdamW LR: {ADAMW_LR}")
    logger.info(f"  Label smoothing: {LABEL_SMOOTHING}")
    logger.info(f"  Gradient clipping: {GRAD_CLIP}")

    train_start_time = time.time()

    for epoch in range(start_epoch, EPOCHS):
        epoch_start = time.time()
        model.train()

        total_train_loss = 0.0
        optimizer.zero_grad()

        for batch_idx in range(num_batches_per_epoch):
            x, y = train_dataset.get_batch(BATCH_SIZE, device)

            logits, _ = model(x)
            loss = compute_loss(logits, y, label_smoothing=LABEL_SMOOTHING)
            scaled_loss = loss / GRADIENT_ACCUMULATION_STEPS
            scaled_loss.backward()

            total_train_loss += loss.item()

            if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

                # Update learning rates
                muon_lr = get_lr_with_warmup_cosine(
                    global_step, warmup_steps, total_steps, MUON_LR
                )
                adamw_lr = get_lr_with_warmup_cosine(
                    global_step, warmup_steps, total_steps, ADAMW_LR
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
                    global_step, warmup_steps, total_steps, MUON_LR
                )
                logger.info(
                    f"  Epoch {epoch + 1}/{EPOCHS} | "
                    f"Batch {batch_idx + 1}/{num_batches_per_epoch} | "
                    f"Loss: {avg_loss:.4f} | PPL: {ppl:.1f} | "
                    f"LR: {current_lr:.6f}"
                )

        avg_train_loss = total_train_loss / num_batches_per_epoch
        train_ppl = math.exp(min(avg_train_loss, 20))

        # Validation
        val_loss = evaluate(model, val_dataset, BATCH_SIZE, device, EVAL_BATCHES)
        val_ppl = math.exp(min(val_loss, 20))

        epoch_time = time.time() - epoch_start

        logger.info(
            f"Epoch {epoch + 1:2d}/{EPOCHS} | "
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
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "global_step": global_step,
                    "best_val_loss": best_val_loss,
                    "epochs_without_improvement": epochs_without_improvement,
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
                    "config": config.to_dict(),
                    "vocab_size": vocab_size,
                },
                OUTPUT_DIR / "best_model.pth",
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
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "global_step": global_step,
                    "best_val_loss": best_val_loss,
                    "epochs_without_improvement": epochs_without_improvement,
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
                    "config": config.to_dict(),
                    "vocab_size": vocab_size,
                },
                OUTPUT_DIR / f"checkpoint_epoch_{epoch + 1}.pth",
            )

        # Always save latest checkpoint for resume
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
                "best_val_loss": best_val_loss,
                "epochs_without_improvement": epochs_without_improvement,
                "val_loss": val_loss,
                "val_ppl": val_ppl,
                "config": config.to_dict(),
                "vocab_size": vocab_size,
            },
            OUTPUT_DIR / "latest_checkpoint.pth",
        )

    # Training complete
    total_time = time.time() - train_start_time
    best_ppl = math.exp(min(best_val_loss, 20))

    logger.info("=" * 60)
    logger.info(f"Training complete in {total_time / 60:.1f} minutes")
    logger.info(f"Best validation loss: {best_val_loss:.4f} (PPL {best_ppl:.1f})")
    logger.info("=" * 60)

    # Final sample generation with best model
    logger.info("Final sample completions (best model):")
    best_state = torch.load(OUTPUT_DIR / "best_model.pth", weights_only=False)
    model.load_state_dict(best_state["model_state_dict"])
    generate_samples(model, tokenizer, device, SAMPLE_PROMPTS, max_new_tokens=30)

    # Save metrics
    metrics = {
        "best_val_loss": best_val_loss,
        "best_val_ppl": best_ppl,
        "total_epochs": epoch + 1,
        "training_time_minutes": total_time / 60,
        "total_params": total_params,
        "vocab_size": vocab_size,
        "hyperparameters": {
            "batch_size": BATCH_SIZE,
            "gradient_accumulation": GRADIENT_ACCUMULATION_STEPS,
            "muon_lr": MUON_LR,
            "adamw_lr": ADAMW_LR,
            "label_smoothing": LABEL_SMOOTHING,
            "grad_clip": GRAD_CLIP,
            "warmup_ratio": WARMUP_RATIO,
        },
    }
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"Model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
