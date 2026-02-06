#!/usr/bin/env python3
"""Download and prepare prompt difficulty classification dataset from HuggingFace.

Dataset: mlfoundations-dev/base_get_difficulty_seed_code (~980K rows)
Target: difficulty column (integer 1-10) grouped into 3 classes:
  Small (1-3) -> 0, Medium (4-7) -> 1, Large (8-10) -> 2
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "difficulty_classification"

LABEL_MAP = {"Small": 0, "Medium": 1, "Large": 2}

# Map raw difficulty (1-10) to grouped category
DIFFICULTY_TO_CATEGORY = {
    1: "Small", 2: "Small", 3: "Small",
    4: "Medium", 5: "Medium", 6: "Medium", 7: "Medium",
    8: "Large", 9: "Large", 10: "Large",
}


def main():
    parser = argparse.ArgumentParser(
        description="Download prompt difficulty classification dataset"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to keep (for subsampling)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Prompt Difficulty Dataset Download")
    print("=" * 60)

    print("\nDownloading dataset from HuggingFace...")
    print("Dataset: mlfoundations-dev/base_get_difficulty_seed_code")

    dataset = load_dataset("mlfoundations-dev/base_get_difficulty_seed_code")

    print(f"\nDataset splits: {list(dataset.keys())}")
    for split in dataset:
        print(f"  {split}: {len(dataset[split]):,} rows")

    # Use the train split and create our own train/test split
    full_data = dataset["train"]
    print(f"\nFull dataset size: {len(full_data):,} rows")

    # Subsample if requested
    if args.max_samples and args.max_samples < len(full_data):
        print(f"\nSubsampling to {args.max_samples:,} examples...")
        full_data = full_data.shuffle(seed=42).select(range(args.max_samples))
        print(f"  Subsampled size: {len(full_data):,}")

    # Create train/test split (90/10)
    split = full_data.train_test_split(test_size=0.1, seed=42)
    train_data = split["train"]
    test_data = split["test"]

    print("\nSplit sizes:")
    print(f"  Train: {len(train_data):,} rows")
    print(f"  Test: {len(test_data):,} rows")

    # Print label mapping
    print(f"\nLabel mapping ({len(LABEL_MAP)} classes):")
    for category, idx in LABEL_MAP.items():
        print(f"  {category} -> class {idx}")

    print("\nDifficulty grouping:")
    print("  Small:  difficulty 1-3")
    print("  Medium: difficulty 4-7")
    print("  Large:  difficulty 8-10")

    train_categories = [
        DIFFICULTY_TO_CATEGORY[ex["difficulty"]] for ex in train_data
    ]
    category_counts = Counter(train_categories)

    print("\nCategory distribution (train):")
    for cat in ["Small", "Medium", "Large"]:
        count = category_counts[cat]
        pct = 100 * count / len(train_data)
        print(f"  {cat}: {count:,} ({pct:.1f}%)")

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
        for i, example in enumerate(train_data):
            category = DIFFICULTY_TO_CATEGORY[example["difficulty"]]
            data = {
                "text": example["problem"],
                "label": LABEL_MAP[category],
                "category": category,
                "difficulty": example["difficulty"],
            }
            f.write(json.dumps(data, ensure_ascii=False) + "\n")

            if (i + 1) % 500000 == 0:
                print(f"  Saved {i + 1:,}/{len(train_data):,}")

    print(f"  Saved {len(train_data):,} training examples")

    # Save test data
    test_path = OUTPUT_DIR / "test.jsonl"
    print(f"\nSaving test data to {test_path}...")
    with open(test_path, "w", encoding="utf-8") as f:
        for i, example in enumerate(test_data):
            category = DIFFICULTY_TO_CATEGORY[example["difficulty"]]
            data = {
                "text": example["problem"],
                "label": LABEL_MAP[category],
                "category": category,
                "difficulty": example["difficulty"],
            }
            f.write(json.dumps(data, ensure_ascii=False) + "\n")

            if (i + 1) % 200000 == 0:
                print(f"  Saved {i + 1:,}/{len(test_data):,}")

    print(f"  Saved {len(test_data):,} test examples")

    # Show sample examples
    print("\n" + "=" * 60)
    print("Sample examples:")
    print("=" * 60)
    for i in range(min(3, len(train_data))):
        ex = train_data[i]
        print(f"\n--- Example {i + 1} ---")
        print(f"Difficulty: {ex['difficulty']} -> {DIFFICULTY_TO_CATEGORY[ex['difficulty']]}")
        print(f"Problem preview: {ex['problem'][:150]}...")

    print("\n" + "=" * 60)
    print("Download complete!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
