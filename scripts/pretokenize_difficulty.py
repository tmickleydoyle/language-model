#!/usr/bin/env python3
"""Pre-tokenize prompt difficulty classification data.

Tokenizes problem text for sequence classification into difficulty levels 1-10.
Outputs tokenized data with labels.
"""

import json
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.tokenizer_hf import HFTokenizer

DATA_DIR = PROJECT_ROOT / "data" / "difficulty_classification"
TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_instruct"
OUTPUT_DIR = PROJECT_ROOT / "data" / "tokenized_difficulty_classification"

MAX_LENGTH = 512

# Global tokenizer for multiprocessing
_tokenizer = None


def init_worker(tokenizer_path: str):
    """Initialize tokenizer in each worker."""
    global _tokenizer
    _tokenizer = HFTokenizer(tokenizer_path)


def tokenize_example(line: str) -> tuple:
    """Tokenize a single example.

    Returns:
        (tokens, label) where tokens is a list of token IDs
    """
    global _tokenizer

    try:
        example = json.loads(line.strip())
        text = example["text"]
        label = example["label"]

        # Tokenize with BOS token
        tokens = [_tokenizer.BOS_TOKEN_ID] + _tokenizer.encode(text)

        # Truncate if too long (leave room for EOS)
        if len(tokens) > MAX_LENGTH - 1:
            tokens = tokens[: MAX_LENGTH - 1]

        # Add EOS token
        tokens = tokens + [_tokenizer.EOS_TOKEN_ID]

        return tokens, label
    except (json.JSONDecodeError, KeyError):
        return None, None


def process_data(input_file: Path, split_name: str) -> tuple:
    """Process a data file and return tokenized data."""
    print(f"\nProcessing {split_name} data from {input_file}...")

    with open(input_file, "r", encoding="utf-8") as f:
        lines = f.readlines()

    print(f"  Loaded {len(lines):,} examples")

    # Process with multiprocessing
    num_workers = min(cpu_count(), 8)
    print(f"  Using {num_workers} workers...")

    all_tokens = []
    all_labels = []

    with Pool(
        num_workers, initializer=init_worker, initargs=(str(TOKENIZER_PATH),)
    ) as pool:
        chunk_size = 50000
        for i in range(0, len(lines), chunk_size):
            chunk = lines[i : i + chunk_size]
            results = pool.map(tokenize_example, chunk)

            for tokens, label in results:
                if tokens is not None:
                    all_tokens.append(tokens)
                    all_labels.append(label)

            print(f"    Processed {min(i + chunk_size, len(lines)):,}/{len(lines):,}")

    print(f"  Valid examples: {len(all_tokens):,}")

    return all_tokens, all_labels


def main():
    print("=" * 60)
    print("Pre-tokenizing Difficulty Classification Data")
    print("=" * 60)

    # Load label map
    label_map_path = DATA_DIR / "label_map.json"
    if not label_map_path.exists():
        print(f"Error: Label map not found at {label_map_path}")
        print("Run download_difficulty_data.py first.")
        sys.exit(1)

    with open(label_map_path, "r", encoding="utf-8") as f:
        label_map = json.load(f)

    print(f"\nLabel map: {label_map}")
    num_classes = len(label_map)

    # Check tokenizer exists
    if not TOKENIZER_PATH.exists():
        print(f"Error: Tokenizer not found at {TOKENIZER_PATH}")
        sys.exit(1)

    # Process training data
    train_file = DATA_DIR / "train.jsonl"
    if not train_file.exists():
        print(f"Error: Training data not found at {train_file}")
        sys.exit(1)

    train_tokens, train_labels = process_data(train_file, "train")

    # Process test data
    test_file = DATA_DIR / "test.jsonl"
    if not test_file.exists():
        print(f"Error: Test data not found at {test_file}")
        sys.exit(1)

    test_tokens, test_labels = process_data(test_file, "test")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save tokenized data
    print(f"\nSaving to {OUTPUT_DIR}...")

    torch.save(
        {
            "tokens": train_tokens,
            "labels": train_labels,
            "label_map": label_map,
            "num_classes": num_classes,
            "max_length": MAX_LENGTH,
        },
        OUTPUT_DIR / "train.pt",
    )

    torch.save(
        {
            "tokens": test_tokens,
            "labels": test_labels,
            "label_map": label_map,
            "num_classes": num_classes,
            "max_length": MAX_LENGTH,
        },
        OUTPUT_DIR / "test.pt",
    )

    # Print statistics
    print("\n" + "=" * 60)
    print("Statistics")
    print("=" * 60)

    train_total_tokens = sum(len(t) for t in train_tokens)
    test_total_tokens = sum(len(t) for t in test_tokens)
    train_avg_length = train_total_tokens / len(train_tokens) if train_tokens else 0
    test_avg_length = test_total_tokens / len(test_tokens) if test_tokens else 0

    print(f"Train: {len(train_tokens):,} examples, {train_total_tokens:,} tokens")
    print(f"  Avg sequence length: {train_avg_length:.1f} tokens")

    print(f"Test: {len(test_tokens):,} examples, {test_total_tokens:,} tokens")
    print(f"  Avg sequence length: {test_avg_length:.1f} tokens")

    print(f"\nNumber of classes: {num_classes}")
    print(f"Max sequence length: {MAX_LENGTH}")

    # Label distribution
    print("\nLabel distribution (train):")
    label_counts = {}
    for label in train_labels:
        label_counts[label] = label_counts.get(label, 0) + 1

    reverse_label_map = {v: k for k, v in label_map.items()}
    for label_id in sorted(label_counts.keys()):
        difficulty = reverse_label_map.get(label_id, f"Label {label_id}")
        count = label_counts[label_id]
        pct = 100 * count / len(train_labels)
        print(f"  Difficulty {difficulty}: {count:,} ({pct:.1f}%)")

    print("\n" + "=" * 60)
    print("Pre-tokenization complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
