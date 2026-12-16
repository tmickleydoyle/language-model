#!/usr/bin/env python3
"""Build a small coding-prompt corpus: about 130K prompts in a few minutes.

Streams the first rows of each source that download_autocomplete_data.py
reads in full, and cleans, filters and deduplicates them the same way. This
is the corpus the 2.8M-parameter demo model is trained on; it is enough to
train a model on a laptop CPU in well under an hour.

Output: data/autocomplete_small/{train,val}.jsonl
"""

import argparse
import itertools
import json
import logging
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from datasets import load_dataset
from download_autocomplete_data import (
    MAX_CHAR_LENGTH,
    MIN_DOCSTRING_PROSE,
    MIN_LENGTH,
    RANDOM_SEED,
    VAL_RATIO,
    clean_text,
    deduplicate,
    is_valid_text,
    log_dataset_summary,
    strip_annotations,
)

logger = logging.getLogger(__name__)

OUTPUT_DIR = PROJECT_ROOT / "data" / "autocomplete_small"

# CodeX-7M is sorted within a shard, so rows are taken from shards spread
# across the dataset instead of from the start of the first one.
CODEX_SHARDS = (0, 8, 16, 24, 32, 40, 48, 56)
CODEX_ROWS_PER_SHARD = 25_000


def stream(
    dataset: str, column: str, rows: int, split: str = "train", **kwargs
) -> list[str]:
    """Take one text column from the first ``rows`` rows of a dataset."""
    try:
        ds = load_dataset(dataset, split=split, streaming=True, **kwargs)
        texts = [
            row[column].strip()
            for row in itertools.islice(ds, rows)
            if isinstance(row.get(column), str)
            and len(row[column].strip()) > MIN_LENGTH
        ]
    except Exception as e:
        logger.warning(f"Failed to load {dataset}: {e}")
        return []
    logger.info(f"  {dataset}: {len(texts):,} texts")
    return texts


def main(output_dir: Path, fraction: float) -> None:
    """Download, clean, deduplicate, and split the corpus."""

    def rows(count: int) -> int:
        return max(1, int(count * fraction))

    random.seed(RANDOM_SEED)

    texts: list[str] = []
    for shard in CODEX_SHARDS:
        texts += stream(
            "Modotte/CodeX-7M-Non-Thinking",
            "input",
            rows(CODEX_ROWS_PER_SHARD),
            data_files=[f"data/shard_{shard:03d}.parquet"],
        )
    texts += stream("ethanker/agentic_coding_dataset", "instruction", rows(20_000))
    texts += stream("google-research-datasets/mbpp", "text", rows(2_000), name="full")
    texts += stream("openai/openai_humaneval", "prompt", rows(500), split="test")
    docstrings = stream(
        "code_search_net", "func_documentation_string", rows(15_000), name="python"
    )
    texts += [
        prose
        for prose in (strip_annotations(text) for text in docstrings)
        if len(prose) >= MIN_DOCSTRING_PROSE
    ]
    problems = stream(
        "mlfoundations-dev/base_get_difficulty_seed_code", "problem", rows(8_000)
    )
    texts += [text[:MAX_CHAR_LENGTH] for text in problems]
    logger.info(f"Total raw texts: {len(texts):,}")

    texts = [clean_text(t) for t in texts]
    texts = [t for t in texts if is_valid_text(t)]
    texts = deduplicate(texts)
    random.shuffle(texts)
    log_dataset_summary(texts, "Final dataset")

    val_size = int(len(texts) * VAL_RATIO)
    splits = {"val": texts[:val_size], "train": texts[val_size:]}

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, split_texts in splits.items():
        with open(output_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for text in split_texts:
                f.write(json.dumps({"text": text}) + "\n")
        logger.info(f"{split}: {len(split_texts):,} prompts")

    logger.info(f"Saved to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and prepare a small coding-prompt corpus."
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Take this fraction of the rows of every source (0.1 for a quick trial).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(output_dir=args.output_dir, fraction=args.fraction)
