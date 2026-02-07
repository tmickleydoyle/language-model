#!/usr/bin/env python3
"""Download and prepare prompt safety classification dataset from HuggingFace.

Datasets:
  - guychuk/benign-malicious-prompt-classification
  - neuralchemy/Prompt-injection-dataset

Binary classification: benign (0) vs malicious (1).
"""

import json
from pathlib import Path

from datasets import Dataset, Features, Value, concatenate_datasets, load_dataset

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "prompt_safety"

DATASETS = [
    {
        "name": "guychuk/benign-malicious-prompt-classification",
        "text_field": "prompt",
        "label_field": "label",
    },
    {
        "name": "neuralchemy/Prompt-injection-dataset",
        "text_field": "prompt",
        "label_field": "label",
    },
]


def download_and_normalize(dataset_config: dict) -> Dataset:
    """Download a dataset and normalize to common schema (text, label)."""
    name = dataset_config["name"]
    text_field = dataset_config["text_field"]
    label_field = dataset_config["label_field"]

    print(f"\n  Downloading: {name}")
    ds = load_dataset(name)
    raw = ds["train"]
    print(f"    Rows: {len(raw):,}")

    normalized = raw.rename_column(text_field, "text")
    if label_field != "label":
        normalized = normalized.rename_column(label_field, "label")
    normalized = normalized.select_columns(["text", "label"])

    # Cast to common schema so concatenation works across datasets
    common_features = Features({"text": Value("string"), "label": Value("int64")})
    normalized = normalized.cast(common_features)

    return normalized


def main():
    print("=" * 60)
    print("Prompt Safety Classification Dataset Download")
    print("=" * 60)

    print("\nDownloading datasets from HuggingFace...")

    parts = []
    for cfg in DATASETS:
        part = download_and_normalize(cfg)
        parts.append(part)

    combined = concatenate_datasets(parts)
    print(f"\nCombined dataset size: {len(combined):,} rows")

    # Split into 90% train / 10% test
    print("\nSplitting into 90% train / 10% test...")
    split = combined.train_test_split(test_size=0.1, seed=42)
    train_data = split["train"]
    test_data = split["test"]

    print(f"\nSplit dataset size:")
    print(f"  Train: {len(train_data):,} rows")
    print(f"  Test: {len(test_data):,} rows")

    # Create label mapping
    label_map = {"benign": 0, "malicious": 1}

    print(f"\nLabel mapping ({len(label_map)} classes):")
    for name, idx in label_map.items():
        print(f"  {idx}: {name}")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save label map
    label_map_path = OUTPUT_DIR / "label_map.json"
    with open(label_map_path, 'w', encoding='utf-8') as f:
        json.dump(label_map, f, indent=2)
    print(f"\nSaved label map to {label_map_path}")

    # Save training data
    train_path = OUTPUT_DIR / "train.jsonl"
    print(f"\nSaving training data to {train_path}...")
    with open(train_path, 'w', encoding='utf-8') as f:
        for i, example in enumerate(train_data):
            data = {
                'text': example['text'],
                'label': example['label']
            }
            f.write(json.dumps(data, ensure_ascii=False) + '\n')

            if (i + 1) % 100000 == 0:
                print(f"  Saved {i + 1:,}/{len(train_data):,}")

    print(f"  Saved {len(train_data):,} training examples")

    # Save test data
    test_path = OUTPUT_DIR / "test.jsonl"
    print(f"\nSaving test data to {test_path}...")
    with open(test_path, 'w', encoding='utf-8') as f:
        for i, example in enumerate(test_data):
            data = {
                'text': example['text'],
                'label': example['label']
            }
            f.write(json.dumps(data, ensure_ascii=False) + '\n')

            if (i + 1) % 10000 == 0:
                print(f"  Saved {i + 1:,}/{len(test_data):,}")

    print(f"  Saved {len(test_data):,} test examples")

    # Show sample examples
    print("\n" + "=" * 60)
    print("Sample examples:")
    print("=" * 60)
    for i in range(min(3, len(train_data))):
        ex = train_data[i]
        label_name = "benign" if ex['label'] == 0 else "malicious"
        print(f"\n--- Example {i + 1} ---")
        print(f"Label: {label_name} ({ex['label']})")
        print(f"Text preview: {ex['text'][:100]}...")

    print("\n" + "=" * 60)
    print("Download complete!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
