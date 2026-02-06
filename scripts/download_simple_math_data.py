#!/usr/bin/env python3
"""Download simple math dataset from HuggingFace.

Downloads the fblgit/simple-math dataset containing ~500K arithmetic problems
(+, -, *, / on floats) and saves as JSONL in Alpaca format.
"""

import json
from pathlib import Path

from datasets import load_dataset

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "simple_math"


def main():
    print("Downloading simple-math dataset from HuggingFace...")

    dataset = load_dataset("fblgit/simple-math", verification_mode="no_checks")

    train_data = dataset["train"]
    test_data = dataset["test"]
    print(f"Train: {len(train_data):,} examples")
    print(f"Test: {len(test_data):,} examples")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split_name, split_data in [("train", train_data), ("test", test_data)]:
        output_file = OUTPUT_DIR / f"{split_name}.jsonl"
        print(f"\nSaving {split_name} to {output_file}...")

        with open(output_file, "w", encoding="utf-8") as f:
            for i, example in enumerate(split_data):
                data = {
                    "instruction": example["instruction"],
                    "input": "",
                    "output": example["output"],
                }
                f.write(json.dumps(data, ensure_ascii=False) + "\n")

                if (i + 1) % 100_000 == 0:
                    print(f"  Saved {i+1:,}/{len(split_data):,}")

        print(f"  Saved {len(split_data):,} examples to {output_file}")

    # Print stats and samples
    print("\nDataset stats:")
    print(f"  Train examples: {len(train_data):,}")
    print(f"  Test examples: {len(test_data):,}")

    print("\nSample examples:")
    for i in range(min(5, len(train_data))):
        ex = train_data[i]
        print(f"\n--- Example {i+1} ---")
        print(f"Instruction: {ex['instruction']}")
        print(f"Output: {ex['output']}")


if __name__ == "__main__":
    main()
