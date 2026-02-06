#!/usr/bin/env python3
"""Download and filter code classification dataset from HuggingFace.

Dataset: kenhktsui/code-natural-language-classification-dataset
Filters to code snippets with size <= 1000 characters.
"""

import json
from pathlib import Path

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "code_classification"


def main():
    print("=" * 60)
    print("Code Classification Dataset Download")
    print("=" * 60)

    print("\nDownloading dataset from HuggingFace...")
    print("Dataset: kenhktsui/code-natural-language-classification-dataset")

    dataset = load_dataset(
        "kenhktsui/code-natural-language-classification-dataset"
    )

    print("\nOriginal dataset size:")
    print(f"  Train: {len(dataset['train']):,} rows")
    print(f"  Test: {len(dataset['test']):,} rows")

    # Filter to size <= 1000 characters (handle None values)
    print("\nFiltering to size <= 1000 characters...")

    train_filtered = dataset['train'].filter(
        lambda x: x['size'] is not None and x['size'] <= 1000,
        num_proc=4
    )
    test_filtered = dataset['test'].filter(
        lambda x: x['size'] is not None and x['size'] <= 1000,
        num_proc=4
    )

    print("\nFiltered dataset size:")
    print(f"  Train: {len(train_filtered):,} rows")
    print(f"  Test: {len(test_filtered):,} rows")

    # Get unique languages and create label mapping
    all_languages = set(train_filtered['language']) | set(test_filtered['language'])
    label_map = {lang: idx for idx, lang in enumerate(sorted(all_languages))}

    print(f"\nLabel mapping ({len(label_map)} classes):")
    for lang, idx in label_map.items():
        print(f"  {idx}: {lang}")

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
        for i, example in enumerate(train_filtered):
            data = {
                'text': example['text'],
                'language': example['language'],
                'label': label_map[example['language']]
            }
            f.write(json.dumps(data, ensure_ascii=False) + '\n')

            if (i + 1) % 500000 == 0:
                print(f"  Saved {i + 1:,}/{len(train_filtered):,}")

    print(f"  Saved {len(train_filtered):,} training examples")

    # Save test data
    test_path = OUTPUT_DIR / "test.jsonl"
    print(f"\nSaving test data to {test_path}...")
    with open(test_path, 'w', encoding='utf-8') as f:
        for i, example in enumerate(test_filtered):
            data = {
                'text': example['text'],
                'language': example['language'],
                'label': label_map[example['language']]
            }
            f.write(json.dumps(data, ensure_ascii=False) + '\n')

            if (i + 1) % 200000 == 0:
                print(f"  Saved {i + 1:,}/{len(test_filtered):,}")

    print(f"  Saved {len(test_filtered):,} test examples")

    # Show sample examples
    print("\n" + "=" * 60)
    print("Sample examples:")
    print("=" * 60)
    for i in range(min(3, len(train_filtered))):
        ex = train_filtered[i]
        print(f"\n--- Example {i + 1} ---")
        print(f"Language: {ex['language']}")
        print(f"Size: {ex['size']} chars")
        print(f"Text preview: {ex['text'][:100]}...")

    print("\n" + "=" * 60)
    print("Download complete!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
