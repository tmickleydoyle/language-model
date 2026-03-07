"""Check prediction distribution on validation data during training.

Loads the latest checkpoint and runs inference on validation data,
printing a histogram of predicted scores and category distribution.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.predict_prompt_complexity import load_model  # noqa: E402

MODEL_PATH = PROJECT_ROOT / "prompt_complexity_model" / "best_model.pth"
TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_autocomplete"
VAL_DATA_PATH = PROJECT_ROOT / "data" / "prompt_complexity" / "val.jsonl"
MAX_LENGTH = 512
BATCH_SIZE = 32
THRESHOLDS = {"small_max": 3.5, "medium_max": 7.5}


def load_val_data(path: Path) -> list[dict]:
    """Load validation JSONL."""
    examples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def score_to_category(score: float) -> str:
    if score <= THRESHOLDS["small_max"]:
        return "Small"
    elif score <= THRESHOLDS["medium_max"]:
        return "Medium"
    return "Large"


def print_histogram(values: list[float], label: str, bins: int = 20):
    """Print a text histogram of values."""
    if not values:
        return
    lo, hi = min(values), max(values)
    if lo == hi:
        print(f"  All values = {lo:.3f}")
        return

    bin_width = (hi - lo) / bins
    counts = [0] * bins
    for v in values:
        idx = min(int((v - lo) / bin_width), bins - 1)
        counts[idx] += 1

    max_count = max(counts)
    bar_max = 50

    print(f"\n  {label} (n={len(values)}, min={lo:.3f}, max={hi:.3f})")
    print(f"  {'Range':>15s}  {'Count':>6s}  Bar")
    print(f"  {'-' * 15}  {'-' * 6}  {'-' * bar_max}")

    for i, count in enumerate(counts):
        range_lo = lo + i * bin_width
        range_hi = range_lo + bin_width
        bar_len = int(count / max_count * bar_max) if max_count > 0 else 0
        bar = "#" * bar_len
        print(f"  {range_lo:6.3f}-{range_hi:6.3f}  {count:6d}  {bar}")


def main():
    if not MODEL_PATH.exists():
        print(f"No checkpoint yet at {MODEL_PATH}")
        print("Wait for the first epoch to complete.")
        sys.exit(1)

    # Load model
    print("Loading model...")
    model, tokenizer, label_map, score_thresholds = load_model(
        str(MODEL_PATH), str(TOKENIZER_PATH)
    )
    device = next(model.parameters()).device
    print(f"Model loaded on {device}")

    # Load checkpoint metadata
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    print(f"Checkpoint epoch: {ckpt.get('epoch', '?')}")
    print(f"Val MSE: {ckpt.get('val_loss', '?')}")
    print(f"Val accuracy: {ckpt.get('val_accuracy', '?')}")

    # Load validation data
    examples = load_val_data(VAL_DATA_PATH)
    print(f"\nRunning inference on {len(examples)} validation examples...")

    true_scores = []
    pred_scores = []
    true_cats = Counter()
    pred_cats = Counter()
    correct = 0

    for i in range(0, len(examples), BATCH_SIZE):
        batch = examples[i : i + BATCH_SIZE]

        batch_tokens = []
        batch_masks = []

        for ex in batch:
            tokens = tokenizer.encode_with_special_tokens(
                ex["text"], add_bos=True, add_eos=True
            )
            if len(tokens) > MAX_LENGTH:
                tokens = tokens[:MAX_LENGTH]

            seq_len = len(tokens)
            mask = [1] * seq_len

            if seq_len < MAX_LENGTH:
                pad_len = MAX_LENGTH - seq_len
                tokens = tokens + [tokenizer.PAD_TOKEN_ID] * pad_len
                mask = mask + [0] * pad_len

            batch_tokens.append(tokens)
            batch_masks.append(mask)

        input_ids = torch.tensor(batch_tokens, dtype=torch.long, device=device)
        attention_mask = torch.tensor(batch_masks, dtype=torch.long, device=device)

        with torch.no_grad():
            preds = model.predict(input_ids, attention_mask)

        for j, ex in enumerate(batch):
            ps = preds[j].item()
            ts = float(ex.get("composite_score", 0.0))
            pred_scores.append(ps)
            true_scores.append(ts)

            tc = score_to_category(ts)
            pc = score_to_category(ps)
            true_cats[tc] += 1
            pred_cats[pc] += 1
            if tc == pc:
                correct += 1

    # Print results
    print_histogram(true_scores, "True Score Distribution")
    print_histogram(pred_scores, "Predicted Score Distribution")

    print("\n  Category Distribution:")
    print(f"  {'Category':>10s}  {'True':>6s}  {'Pred':>6s}")
    print(f"  {'-' * 10}  {'-' * 6}  {'-' * 6}")
    for cat in ["Small", "Medium", "Large"]:
        print(f"  {cat:>10s}  {true_cats[cat]:6d}  {pred_cats[cat]:6d}")

    acc = correct / len(examples)
    print(f"\n  Classification Accuracy: {correct}/{len(examples)} ({acc:.1%})")


if __name__ == "__main__":
    main()
