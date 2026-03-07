"""Download and prepare prompt complexity dataset from HuggingFace.

Dataset: mlfoundations-dev/base_get_difficulty_seed_code (~980K rows)
Uses raw difficulty (1-10) as composite_score for regression training.
Output format matches the existing prompt complexity pipeline (pretokenize/train/eval).
"""

import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).parent.parent

OUTPUT_DIR = PROJECT_ROOT / "data" / "prompt_complexity"

LABEL_MAP = {"small": 0, "medium": 1, "large": 2}

SMALL_MAX = 3.5
MEDIUM_MAX = 7.5


def composite_score_to_category(score: float) -> str:
    """Map composite_score to category using standard thresholds."""
    if score <= SMALL_MAX:
        return "small"
    if score <= MEDIUM_MAX:
        return "medium"
    return "large"


def print_distribution(records: list[dict], split_name: str):
    """Print category and score distribution statistics."""
    category_counts = Counter(r["category"] for r in records)
    total = len(records)

    print(f"\n{split_name} distribution ({total:,} total):")
    for cat in ["small", "medium", "large"]:
        count = category_counts[cat]
        pct = 100 * count / total if total else 0
        print(f"  {cat}: {count:,} ({pct:.1f}%)")

    scores = [r["composite_score"] for r in records]
    print(f"  Score range: {min(scores):.3f} - {max(scores):.3f}")
    print(f"  Score mean:  {sum(scores) / len(scores):.3f}")


def main():
    print("=" * 60)
    print("Prompt Complexity Dataset Download")
    print("=" * 60)

    print("\nDownloading dataset from HuggingFace...")
    print("Dataset: mlfoundations-dev/base_get_difficulty_seed_code")

    dataset = load_dataset("mlfoundations-dev/base_get_difficulty_seed_code")

    print(f"\nDataset splits: {list(dataset.keys())}")
    for split in dataset:
        print(f"  {split}: {len(dataset[split]):,} rows")

    full_data = dataset["train"]
    print(f"\nFull dataset size: {len(full_data):,} rows")

    # Shuffle and split 90/10
    split = full_data.train_test_split(test_size=0.1, seed=42)
    train_data = split["train"]
    val_data = split["test"]

    print("\nSplit sizes:")
    print(f"  Train: {len(train_data):,}")
    print(f"  Val:   {len(val_data):,}")

    # Score mapping info
    print("\nScore mapping: using raw difficulty (1-10) as composite_score")

    print("\nCategory thresholds:")
    print(f"  small:  <= {SMALL_MAX}")
    print(f"  medium: <= {MEDIUM_MAX}")
    print(f"  large:  >  {MEDIUM_MAX}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save label map
    label_map_path = OUTPUT_DIR / "label_map.json"
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(LABEL_MAP, f, indent=2)
    print(f"\nSaved label map to {label_map_path}")

    # Process and save each split
    for split_name, data, filename in [
        ("Train", train_data, "train.jsonl"),
        ("Val", val_data, "val.jsonl"),
    ]:
        output_path = OUTPUT_DIR / filename
        print(f"\nSaving {split_name.lower()} data to {output_path}...")

        records = []
        with open(output_path, "w", encoding="utf-8") as f:
            for i, example in enumerate(data):
                score = float(example["difficulty"])
                category = composite_score_to_category(score)
                record = {
                    "text": example["problem"],
                    "label": LABEL_MAP[category],
                    "composite_score": score,
                    "category": category,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                records.append(record)

                if (i + 1) % 200_000 == 0:
                    print(f"  Saved {i + 1:,}/{len(data):,}")

        print(f"  Saved {len(records):,} examples")
        print_distribution(records, split_name)

    # Show sample examples
    print("\n" + "=" * 60)
    print("Sample examples:")
    print("=" * 60)
    for i in range(min(3, len(train_data))):
        ex = train_data[i]
        score = float(ex["difficulty"])
        cat = composite_score_to_category(score)
        print(f"\n--- Example {i + 1} ---")
        print(f"Difficulty: {ex['difficulty']} -> score {score:.0f} ({cat})")
        print(f"Problem preview: {ex['problem'][:150]}...")

    print("\n" + "=" * 60)
    print("Download complete!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
