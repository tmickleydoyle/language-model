#!/usr/bin/env python3
"""Turn one text column of any Hugging Face dataset into training data.

Streams the dataset, so only the rows that are used get downloaded, and
writes them as {train,val}.jsonl in the format the rest of the pipeline reads:
one JSON object per line with a "text" field.

Usage:
  python scripts/download_hf_dataset.py roneneldan/TinyStories --column text --rows 100000
  python scripts/download_hf_dataset.py wikimedia/wikipedia --config 20231101.simple \
      --column text --rows 50000

Output: data/autocomplete/{train,val}.jsonl
"""

import argparse
import itertools
import json
import logging
import random
import sys
from pathlib import Path

from datasets import load_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "autocomplete"

VAL_RATIO = 0.10
RANDOM_SEED = 42
MIN_CHARS = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write one text column of a Hugging Face dataset as training data."
    )
    parser.add_argument("dataset", help="Dataset name, e.g. roneneldan/TinyStories")
    parser.add_argument("--column", default="text", help="Column holding the text")
    parser.add_argument("--config", default=None, help="Dataset configuration name")
    parser.add_argument("--split", default="train", help="Split to read")
    parser.add_argument("--rows", type=int, default=100_000, help="Rows to read")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info(f"Streaming {args.rows:,} rows of {args.dataset} ({args.split})...")
    dataset = load_dataset(args.dataset, args.config, split=args.split, streaming=True)

    texts = []
    seen = set()
    for row in itertools.islice(dataset, args.rows):
        if args.column not in row:
            logger.error(f"No column '{args.column}'; the dataset has {sorted(row)}")
            sys.exit(1)
        text = row[args.column]
        if not isinstance(text, str):
            continue
        text = text.strip()
        if len(text) >= MIN_CHARS and text not in seen:
            seen.add(text)
            texts.append(text)

    if not texts:
        logger.error("No usable text found.")
        sys.exit(1)

    random.Random(RANDOM_SEED).shuffle(texts)
    val_size = int(len(texts) * VAL_RATIO)
    splits = {"val": texts[:val_size], "train": texts[val_size:]}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, split_texts in splits.items():
        with open(args.output_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for text in split_texts:
                f.write(json.dumps({"text": text}) + "\n")
        chars = sum(len(text) for text in split_texts)
        logger.info(f"{split}: {len(split_texts):,} texts, {chars:,} characters")

    logger.info(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
