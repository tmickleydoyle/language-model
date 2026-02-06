#!/usr/bin/env python3
"""Download and prepare reasoning effort classification dataset from HuggingFace.

Dataset: mlfoundations-dev/openthoughts2
Target: reasoning trace length bucketed into 3 classes:
  low (0-1000) -> 0, medium (1001-5000) -> 1, high (5001+) -> 2
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "reasoning_effort"

LABEL_MAP = {"low": 0, "medium": 1, "high": 2}

# Character count thresholds for bucketing reasoning effort
EFFORT_THRESHOLDS = [1000, 5000]


def get_reasoning_length(row: dict) -> int:
    """Extract reasoning trace character length from a dataset row.

    Tries in order:
      1. <think>...</think> tags in original_reasoning_trace
      2. Raw length of original_reasoning_trace
      3. First assistant turn in conversations
    """
    trace = row.get("original_reasoning_trace") or ""

    if trace:
        # Try extracting content within <think>...</think> tags
        match = re.search(r"<think>(.*?)</think>", trace, re.DOTALL)
        if match:
            return len(match.group(1).strip())
        return len(trace.strip())

    # Fallback: check conversations for assistant turn
    conversations = row.get("conversations") or []
    for turn in conversations:
        if turn.get("role") == "assistant" or turn.get("from") == "gpt":
            content = turn.get("content") or turn.get("value") or ""
            return len(content.strip())

    return 0


def bucket_effort(char_count: int) -> str:
    """Bucket a character count into an effort category."""
    if char_count <= EFFORT_THRESHOLDS[0]:
        return "low"
    elif char_count <= EFFORT_THRESHOLDS[1]:
        return "medium"
    else:
        return "high"


def main():
    parser = argparse.ArgumentParser(
        description="Download reasoning effort classification dataset"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=500_000,
        help="Maximum number of samples to collect from the stream",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Reasoning Effort Dataset Download")
    print("=" * 60)

    print("\nStreaming dataset from HuggingFace...")
    print("Dataset: mlfoundations-dev/openthoughts2")
    print(f"Collecting up to {args.max_samples:,} rows via streaming")

    dataset = load_dataset(
        "mlfoundations-dev/openthoughts2", split="train", streaming=True
    )

    # Collect and process rows from the stream
    rows = []
    for i, example in enumerate(dataset):
        if i >= args.max_samples:
            break

        reasoning_length = get_reasoning_length(example)
        category = bucket_effort(reasoning_length)
        text = example.get("original_problem") or ""
        rows.append(
            {
                "text": text,
                "label": LABEL_MAP[category],
                "category": category,
                "reasoning_length": reasoning_length,
            }
        )

        if (i + 1) % 100_000 == 0:
            print(f"  Streamed {i + 1:,}/{args.max_samples:,} rows...")

    print(f"\nCollected {len(rows):,} rows")

    # Shuffle and split 90/10
    random.seed(42)
    random.shuffle(rows)

    split_idx = int(len(rows) * 0.9)
    train_rows = rows[:split_idx]
    test_rows = rows[split_idx:]

    print("\nSplit sizes:")
    print(f"  Train: {len(train_rows):,} rows")
    print(f"  Test: {len(test_rows):,} rows")

    # Print label mapping
    print(f"\nLabel mapping ({len(LABEL_MAP)} classes):")
    for category, idx in LABEL_MAP.items():
        print(f"  {category} -> class {idx}")

    print("\nEffort bucketing (by reasoning trace char count):")
    print(f"  low:    0 - {EFFORT_THRESHOLDS[0]:,} chars")
    print(f"  medium: {EFFORT_THRESHOLDS[0] + 1:,} - {EFFORT_THRESHOLDS[1]:,} chars")
    print(f"  high:   {EFFORT_THRESHOLDS[1] + 1:,}+ chars")

    # Compute category distribution from already-processed train rows
    category_counts = Counter(row["category"] for row in train_rows)

    print("\nCategory distribution (train):")
    for cat in ["low", "medium", "high"]:
        count = category_counts[cat]
        pct = 100 * count / len(train_rows)
        print(f"  {cat}: {count:,} ({pct:.1f}%)")
        if count < 100:
            print(f"    WARNING: fewer than 100 examples in '{cat}' bucket")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save label map
    label_map_path = OUTPUT_DIR / "label_map.json"
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(LABEL_MAP, f, indent=2)
    print(f"\nSaved label map to {label_map_path}")

    # Save training data
    train_path = OUTPUT_DIR / "train.jsonl"
    print(f"\nSaving training data to {train_path}...")
    with open(train_path, "w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  Saved {len(train_rows):,} training examples")

    # Save test data
    test_path = OUTPUT_DIR / "test.jsonl"
    print(f"\nSaving test data to {test_path}...")
    with open(test_path, "w", encoding="utf-8") as f:
        for row in test_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  Saved {len(test_rows):,} test examples")

    # Show sample examples
    print("\n" + "=" * 60)
    print("Sample examples:")
    print("=" * 60)
    for i in range(min(3, len(train_rows))):
        row = train_rows[i]
        print(f"\n--- Example {i + 1} ---")
        print(f"Reasoning length: {row['reasoning_length']:,} chars -> {row['category']}")
        print(f"Problem preview: {row['text'][:150]}...")

    print("\n" + "=" * 60)
    print("Download complete!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
