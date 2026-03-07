"""Evaluate the prompt complexity regression model on test data.

Reports regression metrics (MAE, MSE, R²), per-class precision/recall/F1,
confusion matrix, score distribution analysis, and example predictions.
"""

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.predict_prompt_complexity import load_model  # noqa: E402

DEFAULT_MODEL_PATH = PROJECT_ROOT / "prompt_complexity_model" / "best_model.pth"
DEFAULT_TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_autocomplete"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "prompt_complexity" / "val.jsonl"
MAX_LENGTH = 512
BATCH_SIZE = 32
CATEGORIES = ["Small", "Medium", "Large"]


def score_to_category(score: float, thresholds: dict) -> str:
    """Map a continuous score to a category name."""
    if score <= thresholds["small_max"]:
        return "Small"
    elif score <= thresholds["medium_max"]:
        return "Medium"
    return "Large"


def load_test_data(path: Path, sample_size: int | None = None) -> list[dict]:
    """Load test examples from JSONL."""
    examples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))

    if sample_size and len(examples) > sample_size:
        random.seed(42)
        examples = random.sample(examples, sample_size)

    return examples


def run_evaluation(
    model, tokenizer, score_thresholds: dict, examples: list[dict]
) -> list[dict]:
    """Run batched inference on test examples."""
    device = next(model.parameters()).device
    results = []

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
            pred_scores = model.predict(input_ids, attention_mask)

        for j, ex in enumerate(batch):
            pred_score = pred_scores[j].item()
            true_score = float(ex.get("composite_score", 0.0))
            true_category = score_to_category(true_score, score_thresholds)
            pred_category = score_to_category(pred_score, score_thresholds)

            results.append(
                {
                    "text": ex["text"],
                    "true_score": true_score,
                    "pred_score": pred_score,
                    "true_category": true_category,
                    "pred_category": pred_category,
                    "correct": true_category == pred_category,
                    "error": pred_score - true_score,
                    "abs_error": abs(pred_score - true_score),
                }
            )

    return results


def print_regression_metrics(results: list[dict]):
    """Print regression metrics: MAE, MSE, RMSE, R²."""
    n = len(results)
    mae = sum(r["abs_error"] for r in results) / n
    mse = sum(r["error"] ** 2 for r in results) / n
    rmse = math.sqrt(mse)

    true_mean = sum(r["true_score"] for r in results) / n
    ss_res = sum(r["error"] ** 2 for r in results)
    ss_tot = sum((r["true_score"] - true_mean) ** 2 for r in results)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # Pearson correlation
    pred_mean = sum(r["pred_score"] for r in results) / n
    cov = sum(
        (r["true_score"] - true_mean) * (r["pred_score"] - pred_mean) for r in results
    )
    std_true = math.sqrt(sum((r["true_score"] - true_mean) ** 2 for r in results))
    std_pred = math.sqrt(sum((r["pred_score"] - pred_mean) ** 2 for r in results))
    correlation = cov / (std_true * std_pred) if std_true * std_pred > 0 else 0.0

    print("\nRegression Metrics:")
    print(f"  MAE:         {mae:.4f}")
    print(f"  MSE:         {mse:.4f}")
    print(f"  RMSE:        {rmse:.4f}")
    print(f"  R²:          {r_squared:.4f}")
    print(f"  Correlation: {correlation:.4f}")


def print_aggregate_metrics(results: list[dict]):
    """Print overall and per-class classification metrics."""
    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    print(f"\nClassification Accuracy: {correct}/{total} ({correct / total:.1%})")

    print(
        f"\n{'Category':>10s} {'Precision':>10s} {'Recall':>10s} {'F1':>10s} {'Support':>10s}"
    )
    print("-" * 55)

    for cat in CATEGORIES:
        tp = sum(
            1
            for r in results
            if r["pred_category"] == cat and r["true_category"] == cat
        )
        fp = sum(
            1
            for r in results
            if r["pred_category"] == cat and r["true_category"] != cat
        )
        fn = sum(
            1
            for r in results
            if r["pred_category"] != cat and r["true_category"] == cat
        )
        support = tp + fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        print(
            f"{cat:>10s} {precision:>10.3f} {recall:>10.3f} {f1:>10.3f} {support:>10d}"
        )


def print_confusion_matrix(results: list[dict]):
    """Print confusion matrix."""
    matrix = defaultdict(lambda: defaultdict(int))
    for r in results:
        matrix[r["true_category"]][r["pred_category"]] += 1

    print("\nConfusion Matrix (rows=true, cols=predicted):")
    print(f"{'':>10s}", end="")
    for cat in CATEGORIES:
        print(f"{cat:>10s}", end="")
    print()

    for true_cat in CATEGORIES:
        print(f"{true_cat:>10s}", end="")
        for pred_cat in CATEGORIES:
            print(f"{matrix[true_cat][pred_cat]:>10d}", end="")
        print()


def print_score_distribution(results: list[dict]):
    """Print score distribution analysis per true category."""
    print("\nScore Distribution by True Category:")
    print("-" * 60)

    for cat in CATEGORIES:
        cat_results = [r for r in results if r["true_category"] == cat]
        if not cat_results:
            continue

        true_scores = [r["true_score"] for r in cat_results]
        pred_scores = [r["pred_score"] for r in cat_results]

        true_mean = sum(true_scores) / len(true_scores)
        pred_mean = sum(pred_scores) / len(pred_scores)
        mae = sum(r["abs_error"] for r in cat_results) / len(cat_results)

        print(f"  {cat} (n={len(cat_results)}):")
        print(
            f"    True score:  mean={true_mean:.3f}, "
            f"min={min(true_scores):.3f}, max={max(true_scores):.3f}"
        )
        print(
            f"    Pred score:  mean={pred_mean:.3f}, "
            f"min={min(pred_scores):.3f}, max={max(pred_scores):.3f}"
        )
        print(f"    MAE:         {mae:.3f}")


def print_error_analysis(results: list[dict]):
    """Print error analysis with score error magnitudes."""
    errors = [r for r in results if not r["correct"]]
    if not errors:
        print("\nNo classification errors to analyze!")
        return

    total_errors = len(errors)
    avg_error = sum(r["abs_error"] for r in errors) / total_errors

    # Bucket by error direction
    over_predict = [r for r in errors if r["error"] > 0]
    under_predict = [r for r in errors if r["error"] < 0]

    print(f"\nError Analysis ({total_errors} misclassifications):")
    print(f"  Avg |error| on misclassified: {avg_error:.3f}")
    print(f"  Over-predicted (score too high):  {len(over_predict)}")
    print(f"  Under-predicted (score too low):  {len(under_predict)}")

    # Error by true category
    for cat in CATEGORIES:
        cat_errors = [r for r in errors if r["true_category"] == cat]
        if cat_errors:
            cat_mae = sum(r["abs_error"] for r in cat_errors) / len(cat_errors)
            print(f"  {cat}: {len(cat_errors)} errors, avg |error|={cat_mae:.3f}")


def print_example_predictions(results: list[dict], n: int = 3):
    """Show example predictions per category."""
    print("\nExample Predictions:")
    print("=" * 70)

    for cat in CATEGORIES:
        cat_correct = [r for r in results if r["true_category"] == cat and r["correct"]]
        cat_wrong = [
            r for r in results if r["true_category"] == cat and not r["correct"]
        ]

        print(f"\n--- {cat} ---")
        print(f"  Correct ({len(cat_correct)} total):")
        for r in cat_correct[:n]:
            _print_example(r, indent=4)

        if cat_wrong:
            print(f"  Incorrect ({len(cat_wrong)} total):")
            for r in cat_wrong[:n]:
                _print_example(r, indent=4)


def _print_example(r: dict, indent: int = 2):
    """Format a single result for display."""
    prefix = " " * indent
    text = r["text"][:80] + "..." if len(r["text"]) > 80 else r["text"]
    text = text.replace("\n", " ")

    print(f"{prefix}Text: {text}")
    print(
        f"{prefix}True: {r['true_category']} ({r['true_score']:.3f})  "
        f"Pred: {r['pred_category']} ({r['pred_score']:.3f})  "
        f"Error: {r['error']:+.3f}"
    )
    print()


def print_prediction_distribution(results: list[dict]):
    """Print distribution of predictions vs true labels."""
    print("\nPrediction Distribution:")
    print(f"{'Category':>10s} {'True':>8s} {'Predicted':>10s}")
    print("-" * 30)

    for cat in CATEGORIES:
        true_count = sum(1 for r in results if r["true_category"] == cat)
        pred_count = sum(1 for r in results if r["pred_category"] == cat)
        print(f"{cat:>10s} {true_count:>8d} {pred_count:>10d}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate prompt complexity regression model"
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=2000,
        help="Number of test examples to evaluate (default: 2000)",
    )
    parser.add_argument("--all", action="store_true", help="Evaluate all test data")
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=str(DEFAULT_TOKENIZER_PATH),
        help="Path to tokenizer directory",
    )
    args = parser.parse_args()

    # Load model
    print("Loading model...")
    model, tokenizer, label_map, score_thresholds = load_model(
        args.model, args.tokenizer
    )
    print(f"Model loaded on {next(model.parameters()).device}")
    print(f"Score thresholds: {score_thresholds}")

    # Load test data
    sample_size = None if args.all else args.sample_size
    if not TEST_DATA_PATH.exists():
        print(f"Error: Test data not found: {TEST_DATA_PATH}")
        sys.exit(1)

    examples = load_test_data(TEST_DATA_PATH, sample_size)
    print(f"Loaded {len(examples)} test examples")

    # Run evaluation
    print("\nRunning evaluation...")
    results = run_evaluation(model, tokenizer, score_thresholds, examples)

    # Print reports
    print_regression_metrics(results)
    print_aggregate_metrics(results)
    print_confusion_matrix(results)
    print_prediction_distribution(results)
    print_score_distribution(results)
    print_error_analysis(results)
    print_example_predictions(results)

    print("\nDone!")


if __name__ == "__main__":
    main()
