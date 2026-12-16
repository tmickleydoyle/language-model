#!/usr/bin/env python3
"""Build a general-English autocomplete corpus, optionally mixed with prompts.

Sources:
  - Simple English Wikipedia: the lead paragraphs of each article (plain,
    everyday vocabulary)
  - SQuAD questions and Alpaca instructions: short questions and requests of
    the kind people type into a chat box

Pass --prompts-dir to append an existing prompt corpus (for example
data/autocomplete_small) so a model trained on the result keeps its coding
prompts. Cleaning, filtering and deduplication are shared with
download_autocomplete_data.py.

Output: data/autocomplete_general/{train,val}.jsonl
"""

import argparse
import json
import logging
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from datasets import load_dataset
from download_autocomplete_data import (
    RANDOM_SEED,
    VAL_RATIO,
    clean_text,
    deduplicate,
    is_valid_text,
    log_dataset_summary,
)

logger = logging.getLogger(__name__)

OUTPUT_DIR = PROJECT_ROOT / "data" / "autocomplete_general"

# Lead paragraphs carry the general statements ("Columbus is the capital of
# Ohio"); later sections drift into lists and detail.
PARAGRAPHS_PER_ARTICLE = 2
MIN_PARAGRAPH_CHARS = 80


def load_simple_wikipedia() -> list[str]:
    """Load the first paragraphs of Simple English Wikipedia articles."""
    logger.info("Loading wikimedia/wikipedia (20231101.simple)...")
    ds = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train")

    texts = []
    for row in ds:
        kept = 0
        for paragraph in row["text"].split("\n\n"):
            paragraph = paragraph.strip()
            # Headings and list fragments have no sentence in them.
            if len(paragraph) < MIN_PARAGRAPH_CHARS or "." not in paragraph:
                continue
            texts.append(paragraph)
            kept += 1
            if kept == PARAGRAPHS_PER_ARTICLE:
                break

    logger.info(f"  Extracted {len(texts):,} paragraphs from Simple English Wikipedia")
    return texts


def load_column(dataset: str, column: str) -> list[str]:
    """Load one text column of a dataset's train split."""
    logger.info(f"Loading {dataset} ({column})...")
    ds = load_dataset(dataset, split="train")
    texts = [row[column].strip() for row in ds if isinstance(row[column], str)]
    logger.info(f"  Extracted {len(texts):,} texts from {dataset}")
    return texts


def load_prompt_corpus(prompts_dir: Path) -> list[str]:
    """Load an existing {train,val}.jsonl prompt corpus."""
    texts = []
    for split in ("train", "val"):
        with open(prompts_dir / f"{split}.jsonl", "r", encoding="utf-8") as f:
            texts.extend(json.loads(line)["text"] for line in f)
    logger.info(f"  Loaded {len(texts):,} prompts from {prompts_dir}")
    return texts


def main(prompts_dir: Path | None, output_dir: Path) -> None:
    """Download, clean, deduplicate, and split the corpus."""
    logger.info("=" * 60)
    logger.info("General English Dataset Download & Preparation")
    logger.info("=" * 60)

    random.seed(RANDOM_SEED)

    sources = {
        "simple_wikipedia": load_simple_wikipedia(),
        "squad_questions": load_column("rajpurkar/squad", "question"),
        "alpaca_instructions": load_column("tatsu-lab/alpaca", "instruction"),
    }
    if prompts_dir is not None:
        sources["prompts"] = load_prompt_corpus(prompts_dir)

    all_texts: list[str] = []
    for name, texts in sources.items():
        texts = [clean_text(t) for t in texts]
        texts = [t for t in texts if is_valid_text(t)]
        log_dataset_summary(texts, name)
        all_texts.extend(texts)

    all_texts = deduplicate(all_texts)
    logger.info(f"After deduplication: {len(all_texts):,}")
    random.shuffle(all_texts)

    val_size = int(len(all_texts) * VAL_RATIO)
    splits = {"val": all_texts[:val_size], "train": all_texts[val_size:]}

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, texts in splits.items():
        with open(output_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for text in texts:
                f.write(json.dumps({"text": text}) + "\n")
        chars = sum(len(t) for t in texts)
        logger.info(f"{split}: {len(texts):,} texts, {chars:,} chars")

    logger.info(f"Saved to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and prepare a general-English autocomplete corpus."
    )
    parser.add_argument(
        "--prompts-dir",
        type=Path,
        default=None,
        help="Existing prompt corpus ({train,val}.jsonl) to mix in.",
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(prompts_dir=args.prompts_dir, output_dir=args.output_dir)
