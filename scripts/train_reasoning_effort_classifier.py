#!/usr/bin/env python3
"""Train a reasoning effort classifier using GPT backbone.

Uses the pre-tokenized reasoning effort dataset to train a sequence
classification model predicting effort categories (none/low/medium/high/super).
"""

import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config
from src.data.classification_dataset import ClassificationDataset
from src.model.classification import create_classification_model
from src.training import create_muon_optimizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("reasoning_effort_classifier_training.log"),
    ],
)
logger = logging.getLogger(__name__)


def get_lr_with_warmup_cosine(
    step: int,
    warmup_steps: int,
    total_steps: int,
    max_lr: float,
    min_lr_ratio: float = 0.1,
) -> float:
    """Get learning rate with linear warmup and cosine decay."""
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    min_lr = max_lr * min_lr_ratio
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def evaluate(model, dataset, batch_size: int, device: str, num_batches: int = 100):
    """Evaluate the model on a dataset.

    Returns:
        Tuple of (loss, accuracy)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for _ in range(num_batches):
            input_ids, attention_mask, labels = dataset.get_batch(batch_size, device)

            logits, loss = model(input_ids, attention_mask, labels)

            total_loss += loss.item()
            predictions = logits.argmax(dim=-1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / num_batches
    accuracy = correct / total if total > 0 else 0.0

    model.train()
    return avg_loss, accuracy


def main():
    print("=" * 60)
    print("Reasoning Effort Classifier Training")
    print("=" * 60)

    # Paths
    TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_instruct"
    DATA_DIR = PROJECT_ROOT / "data" / "tokenized_reasoning_effort"
    OUTPUT_DIR = PROJECT_ROOT / "reasoning_effort_model"

    # Training hyperparameters
    EPOCHS = 15
    BATCH_SIZE = 16
    MAX_LENGTH = 512
    EMBEDDING_DIM = 256
    NUM_HEADS = 4
    NUM_LAYERS = 6

    # Muon optimizer hyperparameters
    MUON_LR = 0.0002
    ADAMW_LR = 3e-5
    MOMENTUM = 0.95
    NS_STEPS = 5

    # Optimization settings
    WEIGHT_DECAY = 0.01
    GRADIENT_ACCUMULATION_STEPS = 4
    EARLY_STOP_PATIENCE = 5
    WARMUP_RATIO = 0.10
    DROPOUT = 0.15

    # Detect device
    if torch.cuda.is_available():
        device = "cuda"
        logger.info(f"Using GPU: {torch.cuda.get_device_name()}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
        logger.info("Using Apple Metal Performance Shaders")
    else:
        device = "cpu"
        logger.info("Using CPU")

    # Load label map to get number of classes
    label_map_path = PROJECT_ROOT / "data" / "reasoning_effort" / "label_map.json"
    if not label_map_path.exists():
        logger.error(f"Label map not found at {label_map_path}")
        logger.error("Run download_reasoning_effort_data.py first.")
        sys.exit(1)

    with open(label_map_path, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    num_classes = len(label_map)
    logger.info(f"Number of classes: {num_classes}")
    logger.info(f"Label map: {label_map}")

    # Load tokenizer to get vocab size
    from src.tokenizer_hf import HFTokenizer

    tokenizer = HFTokenizer(str(TOKENIZER_PATH))
    vocab_size = tokenizer.vocab_size
    logger.info(f"Vocabulary size: {vocab_size}")

    # Load datasets
    logger.info(f"Loading data from {DATA_DIR}...")

    MAX_SAMPLES = 800_000
    train_dataset = ClassificationDataset(
        DATA_DIR / "train.pt",
        max_length=MAX_LENGTH,
        pad_token_id=tokenizer.PAD_TOKEN_ID,
        max_samples=MAX_SAMPLES,
    )
    test_dataset = ClassificationDataset(
        DATA_DIR / "test.pt",
        max_length=MAX_LENGTH,
        pad_token_id=tokenizer.PAD_TOKEN_ID,
    )

    logger.info(f"Train examples: {len(train_dataset):,}")
    logger.info(f"Test examples: {len(test_dataset):,}")

    # Compute inverse-frequency class weights to handle class imbalance
    label_counts = torch.bincount(
        torch.tensor(train_dataset.labels), minlength=num_classes
    ).float()
    logger.info(f"Label counts: {label_counts.tolist()}")
    class_weights = torch.log(label_counts.sum() / label_counts.clamp(min=1))
    class_weights = class_weights / class_weights.sum() * num_classes
    class_weights = class_weights.clamp(min=0.1, max=10.0)
    logger.info(f"Class weights: {class_weights.tolist()}")
    LABEL_SMOOTHING = 0.1

    # Create config
    config = Config(
        vocab_size=vocab_size,
        n_embd=EMBEDDING_DIM,
        n_head=NUM_HEADS,
        n_layer=NUM_LAYERS,
        block_size=MAX_LENGTH,
        batch_size=BATCH_SIZE,
        max_epochs=EPOCHS,
        device=device,
        dropout=DROPOUT,
        learning_rate=ADAMW_LR,
        weight_decay=WEIGHT_DECAY,
    )
    config.seed_everything()

    # Create model
    logger.info("Creating classification model...")
    model = create_classification_model(
        config, num_classes=num_classes, pooling_strategy="mean",
        class_weights=class_weights, label_smoothing=LABEL_SMOOTHING
    )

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
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Training setup
    num_batches_per_epoch = len(train_dataset) // BATCH_SIZE
    total_steps = EPOCHS * num_batches_per_epoch // GRADIENT_ACCUMULATION_STEPS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    global_step = 0

    logger.info("=" * 60)
    logger.info("Starting training")
    logger.info(f"  Epochs: {EPOCHS}")
    logger.info(f"  Batch size: {BATCH_SIZE}")
    logger.info(f"  Gradient accumulation: {GRADIENT_ACCUMULATION_STEPS}")
    logger.info(f"  Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    logger.info(f"  Batches per epoch: {num_batches_per_epoch}")
    logger.info(f"  Total steps: {total_steps}")
    logger.info(f"  Warmup steps: {warmup_steps}")
    logger.info("=" * 60)

    best_val_accuracy = 0.0
    epochs_without_improvement = 0
    train_start_time = time.time()

    for epoch in range(EPOCHS):
        epoch_start_time = time.time()
        model.train()

        total_train_loss = 0.0
        total_correct = 0
        total_samples = 0
        optimizer.zero_grad()

        for batch_idx in range(num_batches_per_epoch):
            # Get batch
            input_ids, attention_mask, labels = train_dataset.get_batch(
                batch_size=BATCH_SIZE, device=device
            )

            # Forward pass
            logits, loss = model(input_ids, attention_mask, labels)
            loss = loss / GRADIENT_ACCUMULATION_STEPS

            # Backward pass
            loss.backward()
            total_train_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS

            # Track accuracy
            with torch.no_grad():
                predictions = logits.argmax(dim=-1)
                total_correct += (predictions == labels).sum().item()
                total_samples += labels.size(0)

            # Optimizer step
            if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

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

            # Progress logging
            if (batch_idx + 1) % 200 == 0:
                avg_loss = total_train_loss / (batch_idx + 1)
                train_acc = total_correct / total_samples if total_samples > 0 else 0
                current_lr = get_lr_with_warmup_cosine(
                    global_step, warmup_steps, total_steps, MUON_LR
                )
                logger.info(
                    f"  Epoch {epoch+1}/{EPOCHS} | Batch {batch_idx+1}/{num_batches_per_epoch} | "
                    f"Loss: {avg_loss:.4f} | Acc: {train_acc:.4f} | LR: {current_lr:.6f}"
                )

        # Epoch statistics
        avg_train_loss = total_train_loss / num_batches_per_epoch
        train_accuracy = total_correct / total_samples if total_samples > 0 else 0

        # Validation
        val_loss, val_accuracy = evaluate(
            model, test_dataset, BATCH_SIZE, device, num_batches=200
        )

        epoch_time = time.time() - epoch_start_time

        logger.info(
            f"Epoch {epoch+1:2d}/{EPOCHS} | "
            f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.4f} | "
            f"Time: {epoch_time:.1f}s"
        )

        # Save best model
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            epochs_without_improvement = 0

            checkpoint_path = OUTPUT_DIR / "best_model.pth"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_accuracy": val_accuracy,
                    "val_loss": val_loss,
                    "config": config.to_dict(),
                    "num_classes": num_classes,
                    "label_map": label_map,
                },
                checkpoint_path,
            )
            logger.info(f"  New best model! Val accuracy: {val_accuracy:.4f}")
        else:
            epochs_without_improvement += 1
            logger.info(f"  No improvement for {epochs_without_improvement} epoch(s)")

            if epochs_without_improvement >= EARLY_STOP_PATIENCE:
                logger.info("  Early stopping triggered!")
                break

        # Regular checkpoint
        if (epoch + 1) % 5 == 0:
            checkpoint_path = OUTPUT_DIR / f"checkpoint_epoch_{epoch+1}.pth"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_accuracy": val_accuracy,
                    "val_loss": val_loss,
                    "config": config.to_dict(),
                    "num_classes": num_classes,
                    "label_map": label_map,
                },
                checkpoint_path,
            )
            logger.info("  Checkpoint saved")

    # Training complete
    total_time = time.time() - train_start_time
    logger.info("=" * 60)
    logger.info(f"Training complete in {total_time/60:.1f} minutes")
    logger.info(f"Best validation accuracy: {best_val_accuracy:.4f}")
    logger.info("=" * 60)

    # Final evaluation on test set
    logger.info("\nFinal evaluation on test set...")
    model.load_state_dict(
        torch.load(OUTPUT_DIR / "best_model.pth", weights_only=False)[
            "model_state_dict"
        ]
    )
    test_loss, test_accuracy = evaluate(
        model, test_dataset, BATCH_SIZE, device, num_batches=500
    )
    logger.info(f"Test Loss: {test_loss:.4f}")
    logger.info(f"Test Accuracy: {test_accuracy:.4f}")

    # Save final metrics
    metrics = {
        "best_val_accuracy": best_val_accuracy,
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
        "total_epochs": epoch + 1,
        "training_time_minutes": total_time / 60,
    }
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"\nModel saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
