#!/usr/bin/env python3
"""Detect language distribution of prompts in the difficulty classification dataset.

Runs langdetect on a sample (or all) rows and prints:
- Language distribution table (code, count, percentage)
- Top 10 languages
- Non-English percentage
- Cross-tabulation of language vs difficulty category
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException

DetectorFactory.seed = 42

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_DATA_PATH = (
    PROJECT_ROOT / "data" / "difficulty_classification" / "train.jsonl"
)


def load_rows(data_path: Path) -> list[dict]:
    rows = []
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def detect_language(text: str) -> str:
    """Return ISO 639-1 language code, or 'unknown' on failure."""
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"


def print_distribution(lang_counts: Counter, total: int):
    print(f"\n{'Language':<12} {'Count':>8} {'Percentage':>10}")
    print("-" * 32)
    for lang, count in lang_counts.most_common():
        pct = count / total * 100
        print(f"{lang:<12} {count:>8} {pct:>9.1f}%")


def print_cross_tab(
    lang_category: dict[str, Counter], categories: list[str]
):
    header = f"{'Language':<12}" + "".join(f"{c:>10}" for c in categories)
    print(f"\n{header}")
    print("-" * (12 + 10 * len(categories)))

    langs = sorted(
        lang_category.keys(),
        key=lambda l: sum(lang_category[l].values()),
        reverse=True,
    )
    for lang in langs[:15]:
        row = f"{lang:<12}"
        for cat in categories:
            row += f"{lang_category[lang].get(cat, 0):>10}"
        print(row)


def main():
    parser = argparse.ArgumentParser(
        description="Detect language distribution in the difficulty dataset.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=10_000,
        help="Number of rows to sample (default: 10000)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all rows instead of sampling",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(DEFAULT_DATA_PATH),
        help=f"Path to JSONL data file (default: {DEFAULT_DATA_PATH})",
    )
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: data file not found at {data_path}")
        sys.exit(1)

    print(f"Loading data from {data_path} ...")
    rows = load_rows(data_path)
    total_rows = len(rows)
    print(f"Total rows: {total_rows:,}")

    if args.all:
        sample = rows
    else:
        sample_size = min(args.sample_size, total_rows)
        random.seed(42)
        sample = random.sample(rows, sample_size)

    print(f"Processing {len(sample):,} rows ...")

    lang_counts: Counter = Counter()
    lang_category: dict[str, Counter] = {}

    for i, row in enumerate(sample, 1):
        lang = detect_language(row["text"])
        category = row.get("category", "Unknown")
        lang_counts[lang] += 1
        lang_category.setdefault(lang, Counter())[category] += 1
        if i % 2000 == 0:
            print(f"  {i:,} / {len(sample):,} done")

    total = sum(lang_counts.values())

    # Full distribution
    print("\n=== Language Distribution ===")
    print_distribution(lang_counts, total)

    # Top 10
    top10 = lang_counts.most_common(10)
    print("\n=== Top 10 Languages ===")
    print(f"\n{'Language':<12} {'Count':>8} {'Percentage':>10}")
    print("-" * 32)
    for lang, count in top10:
        print(f"{lang:<12} {count:>8} {count / total * 100:>9.1f}%")

    # Non-English breakdown
    en_count = lang_counts.get("en", 0)
    non_en = total - en_count
    print(f"\n=== English vs Non-English ===")
    print(f"English:     {en_count:>8} ({en_count / total * 100:.1f}%)")
    print(f"Non-English: {non_en:>8} ({non_en / total * 100:.1f}%)")

    # Cross-tabulation
    categories = ["Easy", "Medium", "Hard"]
    print("\n=== Language x Difficulty Category (top 15 languages) ===")
    print_cross_tab(lang_category, categories)


if __name__ == "__main__":
    main()
