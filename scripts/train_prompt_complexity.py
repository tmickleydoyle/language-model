"""Train a regression model for prompt complexity prediction.

Uses a pretrained autocomplete backbone with a regression head
(MSE loss on continuous composite scores). Supports Muon+AdamW optimizer,
warmup+cosine LR scheduling, gradient accumulation, and early stopping.
"""

import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Tuple

import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config  # noqa: E402
from src.model.classification import create_regression_model  # noqa: E402
from src.training import create_muon_optimizer  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("prompt_complexity_training.log"),
    ],
)
logger = logging.getLogger(__name__)

# --- Hyperparameters ---
EPOCHS = 15
BATCH_SIZE = 16
MAX_LENGTH = 512
MUON_LR = 0.0002
ADAMW_LR = 3e-5
MOMENTUM = 0.95
NS_STEPS = 5
WEIGHT_DECAY = 0.01
GRADIENT_ACCUMULATION_STEPS = 4
EARLY_STOP_PATIENCE = 5
WARMUP_RATIO = 0.10
DROPOUT = 0.1

# --- Paths ---
DATA_DIR = PROJECT_ROOT / "data" / "tokenized_prompt_complexity"
PRETRAINED_CHECKPOINT = PROJECT_ROOT / "autocomplete_model" / "best_model.pth"
LABEL_MAP_PATH = PROJECT_ROOT / "data" / "prompt_complexity" / "label_map.json"
TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_autocomplete"
OUTPUT_DIR = PROJECT_ROOT / "prompt_complexity_model"

# --- Score thresholds for category accuracy ---
SCORE_THRESHOLDS = {"small_max": 3.5, "medium_max": 7.5}


def score_to_category(score: float) -> int:
    """Map a continuous score to a category index (0=small, 1=medium, 2=large)."""
    if score <= SCORE_THRESHOLDS["small_max"]:
        return 0
    elif score <= SCORE_THRESHOLDS["medium_max"]:
        return 1
    return 2


class RegressionDataset:
    """Dataset for regression with continuous float targets.

    Pre-pads all tokens into a single tensor at load time for fast
    vectorized batch indexing (no per-example overhead in get_batch).
    """

    def __init__(self, data_path: str | Path, max_length: int, pad_token_id: int):
        data_path = Path(data_path)
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")

        data = torch.load(data_path, weights_only=False)
        tokens_list = data["tokens"]
        n = len(tokens_list)

        # Pre-pad all sequences into a single tensor
        self.tokens = torch.full((n, max_length), pad_token_id, dtype=torch.long)
        self.masks = torch.zeros((n, max_length), dtype=torch.long)
        for i, toks in enumerate(tokens_list):
            seq_len = min(len(toks), max_length)
            self.tokens[i, :seq_len] = torch.tensor(toks[:seq_len])
            self.masks[i, :seq_len] = 1

        self.scores = torch.tensor(data["scores"], dtype=torch.float)

    def __len__(self) -> int:
        return len(self.scores)

    def get_batch(
        self, batch_size: int, device: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get a random batch of (input_ids, attention_mask, scores)."""
        indices = torch.randint(len(self.scores), (batch_size,))
        return (
            self.tokens[indices].to(device),
            self.masks[indices].to(device),
            self.scores[indices].to(device),
        )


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


def evaluate(model, dataset, batch_size, device, num_batches=100):
    """Evaluate model: returns (avg_mse_loss, category_accuracy)."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for _ in range(num_batches):
            input_ids, attention_mask, scores = dataset.get_batch(batch_size, device)
            pred_scores, loss = model(input_ids, attention_mask, scores)

            total_loss += loss.item()

            # Category accuracy via thresholding
            pred_cats = torch.tensor(
                [score_to_category(s) for s in pred_scores.squeeze(-1).cpu().tolist()],
                device=device,
            )
            true_cats = torch.tensor(
                [score_to_category(s) for s in scores.cpu().tolist()],
                device=device,
            )
            total_correct += (pred_cats == true_cats).sum().item()
            total_samples += scores.size(0)

    model.train()
    avg_loss = total_loss / num_batches
    accuracy = total_correct / total_samples if total_samples > 0 else 0.0
    return avg_loss, accuracy


def load_pretrained_backbone(model, checkpoint_path: Path, device: str):
    """Load pretrained autocomplete weights into the regression backbone."""
    if not checkpoint_path.exists():
        logger.warning(f"Pretrained checkpoint not found: {checkpoint_path}")
        logger.warning("Training from scratch.")
        return

    logger.info(f"Loading pretrained backbone from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    pretrained_state = checkpoint.get("model_state_dict", checkpoint)

    # Map pretrained keys to backbone keys
    backbone_state = {}
    for key, value in pretrained_state.items():
        if "lm_head" in key:
            continue

        if key.startswith("backbone."):
            backbone_key = key
        else:
            backbone_key = f"backbone.{key}"

        backbone_state[backbone_key] = value

    # Load matching keys
    model_state = model.state_dict()
    loaded_keys = []
    for key, value in backbone_state.items():
        if key in model_state and model_state[key].shape == value.shape:
            model_state[key] = value
            loaded_keys.append(key)

    model.load_state_dict(model_state)
    logger.info(f"Loaded {len(loaded_keys)} pretrained weights into backbone")


def main():
    # --- Device ---
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    logger.info(f"Using device: {device}")

    # --- Label map ---
    if not LABEL_MAP_PATH.exists():
        logger.error(f"Label map not found: {LABEL_MAP_PATH}")
        sys.exit(1)

    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    num_classes = len(label_map)
    logger.info(f"Label map: {label_map} ({num_classes} classes)")

    # --- Tokenizer (for vocab_size) ---
    from src.tokenizer_hf import HFTokenizer

    tokenizer = HFTokenizer(str(TOKENIZER_PATH))
    vocab_size = tokenizer.vocab_size
    logger.info(f"Vocab size: {vocab_size}")

    # --- Data ---
    train_dataset = RegressionDataset(
        DATA_DIR / "train.pt",
        max_length=MAX_LENGTH,
        pad_token_id=tokenizer.PAD_TOKEN_ID,
    )
    test_dataset = RegressionDataset(
        DATA_DIR / "test.pt",
        max_length=MAX_LENGTH,
        pad_token_id=tokenizer.PAD_TOKEN_ID,
    )
    logger.info(f"Train: {len(train_dataset)} examples")
    logger.info(f"Test: {len(test_dataset)} examples")

    # --- Config (read from pretrained checkpoint if available) ---
    if PRETRAINED_CHECKPOINT.exists():
        pt_ckpt = torch.load(
            PRETRAINED_CHECKPOINT, map_location=device, weights_only=False
        )
        pt_config = pt_ckpt.get("config", {})
        n_embd = pt_config.get("n_embd", 512)
        n_head = pt_config.get("n_head", 8)
        n_layer = pt_config.get("n_layer", 12)
        n_kv_head = pt_config.get("n_kv_head", 2)
        logger.info(
            f"Using pretrained config: n_embd={n_embd}, n_head={n_head}, "
            f"n_layer={n_layer}, n_kv_head={n_kv_head}"
        )
    else:
        n_embd, n_head, n_layer, n_kv_head = 512, 8, 12, 2
        logger.info("Using default architecture config")

    config = Config(
        vocab_size=vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        n_kv_head=n_kv_head,
        block_size=MAX_LENGTH,
        dropout=DROPOUT,
        attention_type="gqa",
        position_encoding_type="rope",
        use_moe=False,
        batch_size=BATCH_SIZE,
        learning_rate=ADAMW_LR,
        weight_decay=WEIGHT_DECAY,
        device=device,
    )

    # --- Model ---
    model = create_regression_model(
        config, num_classes=num_classes, pooling_strategy="mean"
    )
    load_pretrained_backbone(model, PRETRAINED_CHECKPOINT, device)

    # --- Optimizer ---
    optimizer = create_muon_optimizer(
        model, MUON_LR, ADAMW_LR, MOMENTUM, WEIGHT_DECAY, NS_STEPS
    )

    # --- Training schedule ---
    num_batches_per_epoch = len(train_dataset) // BATCH_SIZE
    total_steps = EPOCHS * num_batches_per_epoch // GRADIENT_ACCUMULATION_STEPS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    logger.info(
        f"Training: {EPOCHS} epochs, {num_batches_per_epoch} batches/epoch, "
        f"{total_steps} total steps, {warmup_steps} warmup steps"
    )

    # --- Training loop ---
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    patience_counter = 0
    global_step = 0

    model.train()
    optimizer.zero_grad()

    for epoch in range(EPOCHS):
        epoch_start = time.time()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_samples = 0

        for batch_idx in range(num_batches_per_epoch):
            input_ids, attention_mask, scores = train_dataset.get_batch(
                BATCH_SIZE, device
            )
            pred_scores, loss = model(input_ids, attention_mask, scores)

            loss = loss / GRADIENT_ACCUMULATION_STEPS
            loss.backward()
            epoch_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS

            # Category accuracy via thresholding
            with torch.no_grad():
                pred_cats = [
                    score_to_category(s) for s in pred_scores.squeeze(-1).cpu().tolist()
                ]
                true_cats = [score_to_category(s) for s in scores.cpu().tolist()]
                epoch_correct += sum(p == t for p, t in zip(pred_cats, true_cats))
                epoch_samples += scores.size(0)

            if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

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

            if (batch_idx + 1) % 200 == 0:
                avg_loss = epoch_loss / (batch_idx + 1)
                acc = epoch_correct / epoch_samples if epoch_samples > 0 else 0
                logger.info(
                    f"Epoch {epoch + 1}/{EPOCHS} batch {batch_idx + 1}/{num_batches_per_epoch} "
                    f"mse={avg_loss:.4f} acc={acc:.4f} lr={muon_lr:.6f}"
                )

        # --- Epoch evaluation ---
        epoch_time = time.time() - epoch_start
        train_acc = epoch_correct / epoch_samples if epoch_samples > 0 else 0
        val_loss, val_acc = evaluate(model, test_dataset, BATCH_SIZE, device, 200)

        logger.info(
            f"Epoch {epoch + 1}/{EPOCHS} ({epoch_time:.1f}s): "
            f"train_acc={train_acc:.4f} val_mse={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        # --- Save best model (by val loss / MSE) ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "val_accuracy": val_acc,
                    "val_loss": val_loss,
                    "config": config.to_dict(),
                    "num_classes": num_classes,
                    "label_map": label_map,
                    "score_thresholds": SCORE_THRESHOLDS,
                },
                OUTPUT_DIR / "best_model.pth",
            )
            logger.info(
                f"New best model saved (val_mse={val_loss:.4f}, val_acc={val_acc:.4f})"
            )
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                logger.info(
                    f"Early stopping after {epoch + 1} epochs "
                    f"(best val_mse={best_val_loss:.4f})"
                )
                break

        # --- Regular checkpoint ---
        if (epoch + 1) % 5 == 0:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "val_accuracy": val_acc,
                    "val_loss": val_loss,
                    "config": config.to_dict(),
                    "num_classes": num_classes,
                    "label_map": label_map,
                    "score_thresholds": SCORE_THRESHOLDS,
                },
                OUTPUT_DIR / f"checkpoint_epoch_{epoch + 1}.pth",
            )

    # --- Final evaluation ---
    logger.info("\nFinal evaluation on best model...")
    best_ckpt = torch.load(
        OUTPUT_DIR / "best_model.pth", map_location=device, weights_only=False
    )
    model.load_state_dict(best_ckpt["model_state_dict"])
    final_loss, final_acc = evaluate(model, test_dataset, BATCH_SIZE, device, 500)
    logger.info(f"Final test MSE: {final_loss:.4f}")
    logger.info(f"Final test accuracy: {final_acc:.4f}")

    # --- Save metrics ---
    metrics = {
        "best_epoch": best_ckpt["epoch"],
        "best_val_mse": best_val_loss,
        "best_val_accuracy": best_ckpt["val_accuracy"],
        "final_test_mse": final_loss,
        "final_test_accuracy": final_acc,
        "epochs_trained": epoch + 1,
        "total_steps": global_step,
        "score_thresholds": SCORE_THRESHOLDS,
        "hyperparameters": {
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "muon_lr": MUON_LR,
            "adamw_lr": ADAMW_LR,
            "gradient_accumulation": GRADIENT_ACCUMULATION_STEPS,
            "dropout": DROPOUT,
            "n_embd": n_embd,
            "n_head": n_head,
            "n_layer": n_layer,
        },
    }
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved to {OUTPUT_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
