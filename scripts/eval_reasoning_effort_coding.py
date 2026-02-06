#!/usr/bin/env python3
"""Evaluate the trained reasoning effort classifier on coding-related prompts.

Filters test data to coding examples only and provides:
- Overall accuracy and per-category precision/recall/F1 on coding subset
- Confusion matrix (3x3)
- Language-specific breakdown (Python, JavaScript, etc.)
- Misclassified coding examples
- Boundary analysis (near-boundary misclassifications at 1000, 5000 chars)
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.predict_reasoning_effort import load_model

DEFAULT_MODEL_PATH = PROJECT_ROOT / "reasoning_effort_model" / "best_model.pth"
DEFAULT_TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_instruct"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "reasoning_effort" / "test.jsonl"
MAX_LENGTH = 512
BATCH_SIZE = 32
CATEGORIES = ["low", "medium", "high"]

# Boundary thresholds for analysis (char counts near bucket edges)
BOUNDARY_RANGES = {
    1000: (800, 1200),
    5000: (4000, 6000),
}

# Keywords for identifying coding-related prompts
CODING_KEYWORDS = [
    "code",
    "program",
    "function",
    "implement",
    "algorithm",
    "debug",
    "python",
    "javascript",
    "java",
    "rust",
    "ruby",
    "c++",
    "golang",
    "typescript",
    "sql",
    "html",
    "css",
    "api",
    "class",
    "method",
    "variable",
    "loop",
    "array",
    "string",
    "integer",
    "boolean",
    "compile",
    "runtime",
    "syntax",
    "bug",
    "test",
    "unit test",
]

# Language detection patterns
LANGUAGES = {
    "python": ["python", "py", "def ", "import ", "print("],
    "javascript": ["javascript", "js", "const ", "let ", "=>", "node"],
    "typescript": ["typescript", "ts"],
    "java": ["java", "public class", "public static void"],
    "rust": ["rust", "fn ", "let mut", "impl "],
    "go": ["golang", "go", "func ", "package main"],
    "c++": ["c++", "cpp", "#include", "std::"],
    "ruby": ["ruby", "def ", "end", "puts"],
    "sql": ["sql", "select", "insert", "update", "delete"],
}


def is_coding_example(text: str) -> bool:
    """Check if example is coding-related based on keywords."""
    text_lower = text.lower()
    return any(kw in text_lower for kw in CODING_KEYWORDS)


def detect_language(text: str) -> str:
    """Detect primary programming language mentioned in prompt."""
    text_lower = text.lower()
    for lang, keywords in LANGUAGES.items():
        if any(kw in text_lower for kw in keywords):
            return lang
    return "other"


def load_test_data(
    path: Path, sample_size: int = None, coding_only: bool = True
) -> List[dict]:
    """Load test examples from JSONL file, optionally filtering to coding only."""
    examples = []
    total_count = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            total_count += 1
            ex = json.loads(line)
            if coding_only and not is_coding_example(ex["text"]):
                continue
            ex["detected_language"] = detect_language(ex["text"])
            examples.append(ex)

    if coding_only:
        print(
            f"Filtered to {len(examples)} coding examples "
            f"from {total_count} total ({100 * len(examples) / total_count:.1f}%)"
        )

    if sample_size and sample_size < len(examples):
        random.seed(42)
        examples = random.sample(examples, sample_size)

    return examples


def run_evaluation(
    model: torch.nn.Module,
    tokenizer,
    label_map: Dict[int, str],
    examples: List[dict],
) -> List[dict]:
    """Run batched inference on all examples and collect results."""
    device = next(model.parameters()).device
    results = []

    for batch_start in range(0, len(examples), BATCH_SIZE):
        batch = examples[batch_start : batch_start + BATCH_SIZE]

        all_tokens = []
        all_masks = []
        for ex in batch:
            tokens = tokenizer.encode_with_special_tokens(
                ex["text"], add_bos=True, add_eos=True
            )
            if len(tokens) > MAX_LENGTH:
                tokens = tokens[:MAX_LENGTH]
            mask = [1] * len(tokens)
            pad_len = MAX_LENGTH - len(tokens)
            if pad_len > 0:
                tokens = tokens + [tokenizer.PAD_TOKEN_ID] * pad_len
                mask = mask + [0] * pad_len
            all_tokens.append(tokens)
            all_masks.append(mask)

        input_ids = torch.tensor(all_tokens, dtype=torch.long, device=device)
        attention_mask = torch.tensor(all_masks, dtype=torch.long, device=device)

        with torch.no_grad():
            logits, _ = model(input_ids, attention_mask)
            probs = F.softmax(logits, dim=-1)

        for i, ex in enumerate(batch):
            pred_idx = probs[i].argmax().item()
            pred_category = label_map[pred_idx]
            confidence = {
                label_map[j]: probs[i, j].item() for j in range(probs.size(1))
            }
            results.append(
                {
                    "text": ex["text"],
                    "true_category": ex["category"],
                    "pred_category": pred_category,
                    "reasoning_length": ex["reasoning_length"],
                    "confidence": confidence,
                    "correct": pred_category == ex["category"],
                    "detected_language": ex.get("detected_language", "other"),
                }
            )

        done = min(batch_start + BATCH_SIZE, len(examples))
        if done % 200 < BATCH_SIZE or done == len(examples):
            print(f"  Processed {done}/{len(examples)} examples", end="\r")

    print()
    return results


def print_aggregate_metrics(results: List[dict]):
    """Print overall accuracy and per-category precision, recall, F1."""
    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    print(f"\nOverall Accuracy: {correct}/{total} ({100 * correct / total:.1f}%)")

    print(
        f"\n{'Category':<10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}"
    )
    print("-" * 52)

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

        print(f"{cat:<10} {precision:>10.3f} {recall:>10.3f} {f1:>10.3f} {support:>10}")


def print_confusion_matrix(results: List[dict]):
    """Print a 3x3 confusion matrix."""
    matrix = defaultdict(lambda: defaultdict(int))
    for r in results:
        matrix[r["true_category"]][r["pred_category"]] += 1

    print("\nConfusion Matrix (rows=true, cols=predicted):")
    header = f"{'':>10}" + "".join(f"{cat:>10}" for cat in CATEGORIES)
    print(header)
    print("-" * (10 + 10 * len(CATEGORIES)))
    for true_cat in CATEGORIES:
        row = f"{true_cat:>10}"
        for pred_cat in CATEGORIES:
            row += f"{matrix[true_cat][pred_cat]:>10}"
        print(row)


def print_language_breakdown(results: List[dict]):
    """Print accuracy breakdown by detected programming language."""
    print("\n" + "=" * 70)
    print("Language Breakdown")
    print("=" * 70)

    lang_stats: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"total": 0, "correct": 0}
    )

    for r in results:
        lang = r["detected_language"]
        lang_stats[lang]["total"] += 1
        if r["correct"]:
            lang_stats[lang]["correct"] += 1

    print(f"\n{'Language':<15} {'Total':>10} {'Correct':>10} {'Accuracy':>10}")
    print("-" * 47)

    sorted_langs = sorted(lang_stats.items(), key=lambda x: x[1]["total"], reverse=True)

    for lang, stats in sorted_langs:
        accuracy = 100 * stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        marker = " <-- LOW" if accuracy < 80 and stats["total"] >= 10 else ""
        print(
            f"{lang:<15} {stats['total']:>10} {stats['correct']:>10} "
            f"{accuracy:>9.1f}%{marker}"
        )


def print_example_analysis(results: List[dict]):
    """Print 3 correct and 3 incorrect examples per category."""
    print("\n" + "=" * 70)
    print("Example Analysis (per category)")
    print("=" * 70)

    for cat in CATEGORIES:
        cat_results = [r for r in results if r["true_category"] == cat]
        correct = [r for r in cat_results if r["correct"]]
        incorrect = [r for r in cat_results if not r["correct"]]

        print(
            f"\n--- {cat} (total={len(cat_results)}, "
            f"correct={len(correct)}, incorrect={len(incorrect)}) ---"
        )

        print("\n  Correct predictions:")
        for r in correct[:3]:
            _print_example(r, indent=4)

        if incorrect:
            print("\n  Incorrect predictions:")
            for r in incorrect[:3]:
                _print_example(r, indent=4)
        else:
            print(f"\n  No incorrect predictions for {cat}.")


def print_misclassified_coding_examples(results: List[dict]):
    """Print coding-specific misclassified examples with language context."""
    wrong = [r for r in results if not r["correct"]]
    if not wrong:
        print("\nNo misclassified coding examples found.")
        return

    print("\n" + "=" * 70)
    print("Misclassified Coding Examples")
    print("=" * 70)

    # Group by detected language
    by_lang: Dict[str, List[dict]] = defaultdict(list)
    for r in wrong:
        by_lang[r["detected_language"]].append(r)

    # Sort languages by number of misclassifications
    sorted_langs = sorted(by_lang.items(), key=lambda x: len(x[1]), reverse=True)

    for lang, examples in sorted_langs[:5]:
        print(f"\n--- {lang.upper()} ({len(examples)} misclassified) ---")
        for r in examples[:2]:
            _print_example(r, indent=2)


def print_worst_misses(results: List[dict]):
    """Print examples where the model was most confident but wrong."""
    wrong = [r for r in results if not r["correct"]]
    if not wrong:
        print("\nNo wrong predictions found.")
        return

    wrong.sort(key=lambda r: r["confidence"][r["pred_category"]], reverse=True)

    print("\n" + "=" * 70)
    print("Worst Misses (highest confidence in wrong answer)")
    print("=" * 70)

    for r in wrong[:5]:
        _print_example(r, indent=2)


def print_boundary_analysis(results: List[dict]):
    """Print misclassifications near category boundaries.

    Boundaries at 1000 and 5000 character thresholds.
    """
    print("\n" + "=" * 70)
    print("Boundary Confusion (near threshold misclassifications)")
    print("=" * 70)

    for threshold, (lo, hi) in BOUNDARY_RANGES.items():
        boundary_results = [r for r in results if lo <= r["reasoning_length"] <= hi]
        boundary_wrong = [r for r in boundary_results if not r["correct"]]

        total_near = len(boundary_results)
        wrong_near = len(boundary_wrong)

        print(
            f"\n  Threshold {threshold:,} chars (range {lo:,}-{hi:,}):"
            f" {total_near} examples, {wrong_near} misclassified"
        )

        if boundary_wrong:
            for r in boundary_wrong[:3]:
                _print_example(r, indent=4)
        else:
            print("    No misclassifications near this boundary.")


def _print_example(r: dict, indent: int = 2):
    """Print a single example result."""
    prefix = " " * indent
    text = r["text"].strip().replace("\n", " ")
    if len(text) > 120:
        text = text[:117] + "..."

    conf_str = ", ".join(
        f"{cat}: {r['confidence'].get(cat, 0):.1%}" for cat in CATEGORIES
    )

    lang = r.get("detected_language", "unknown")

    print(f"{prefix}Text: {text}")
    print(
        f"{prefix}True: {r['true_category']} (reasoning_length={r['reasoning_length']:,})  "
        f"Pred: {r['pred_category']}  "
        f"Lang: {lang}  "
        f"{'CORRECT' if r['correct'] else 'WRONG'}"
    )
    print(f"{prefix}Confidence: [{conf_str}]")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate reasoning effort classifier on coding-related prompts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/eval_reasoning_effort_coding.py                     # 1000 coding samples
  python scripts/eval_reasoning_effort_coding.py --sample-size 5000  # larger sample
  python scripts/eval_reasoning_effort_coding.py --all               # all coding examples
  python scripts/eval_reasoning_effort_coding.py --include-all       # include non-coding too
        """,
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=1000,
        help="Number of test examples to evaluate (default: 1000)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate on all coding examples (overrides --sample-size)",
    )
    parser.add_argument(
        "--include-all",
        action="store_true",
        help="Include non-coding examples in evaluation",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help=f"Path to model checkpoint (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=str(DEFAULT_TOKENIZER_PATH),
        help=f"Path to tokenizer (default: {DEFAULT_TOKENIZER_PATH})",
    )
    args = parser.parse_args()

    # Load model
    print("Loading model...")
    try:
        model, tokenizer, label_map = load_model(Path(args.model), Path(args.tokenizer))
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)
    print(f"Model loaded. Categories: {sorted(label_map.values())}")

    # Load test data
    if not TEST_DATA_PATH.exists():
        print(f"Error: Test data not found at {TEST_DATA_PATH}")
        print("Run scripts/download_reasoning_effort_data.py first.")
        sys.exit(1)

    coding_only = not args.include_all
    sample_size = None if args.all else args.sample_size
    examples = load_test_data(
        TEST_DATA_PATH, sample_size=sample_size, coding_only=coding_only
    )

    subset_desc = "coding examples" if coding_only else "all examples"
    sample_desc = " (sampled)" if sample_size else " (full set)"
    print(f"Loaded {len(examples)} {subset_desc}{sample_desc}")

    if len(examples) == 0:
        print("Error: No examples to evaluate after filtering.")
        sys.exit(1)

    # Run evaluation
    print("\nRunning predictions...")
    results = run_evaluation(model, tokenizer, label_map, examples)

    # Print reports
    print_aggregate_metrics(results)
    print_confusion_matrix(results)
    print_language_breakdown(results)
    print_example_analysis(results)
    print_misclassified_coding_examples(results)
    print_worst_misses(results)
    print_boundary_analysis(results)


if __name__ == "__main__":
    main()
