#!/usr/bin/env python3
"""Pre-tokenize autocomplete prompts as individual examples for SFT.

Unlike base training (which concatenates all prompts into one flat sequence
and samples random windows), SFT tokenizes each prompt as a standalone example:

    [BOS] + prompt_tokens + [EOS]

This teaches the model the complete start -> generate -> stop pattern,
so it learns to emit EOS after producing one complete prompt sentence.

Loss is computed on all tokens (including EOS) so the model learns when to stop.

Input:  data/autocomplete/{train,val}.jsonl  (same data as base training)
Output: data/tokenized_sft/{train,val}.pt
"""

import json
import logging
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.tokenizer_hf import HFTokenizer  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

DATA_DIR = PROJECT_ROOT / "data" / "autocomplete"
TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_autocomplete"
OUTPUT_DIR = PROJECT_ROOT / "data" / "tokenized_sft"

MAX_TOKENS_PER_PROMPT = 512

# Global tokenizer for multiprocessing workers
_tokenizer = None


def init_worker(tokenizer_path: str) -> None:
    """Initialize tokenizer in each worker process."""
    global _tokenizer
    _tokenizer = HFTokenizer(tokenizer_path)


def tokenize_prompt(line: str) -> list[int] | None:
    """Parse a JSONL line and tokenize as [BOS] + tokens + [EOS].

    Returns:
        Token list, or None if invalid.
    """
    global _tokenizer

    line = line.strip()
    if not line:
        return None

    try:
        text = json.loads(line)["text"]
    except (json.JSONDecodeError, KeyError):
        return None

    if not text or len(text.strip()) < 10:
        return None

    tokens = _tokenizer.encode(text.strip())

    # Truncate (reserve 2 for BOS/EOS)
    if len(tokens) > MAX_TOKENS_PER_PROMPT - 2:
        tokens = tokens[: MAX_TOKENS_PER_PROMPT - 2]

    # Skip very short prompts
    if len(tokens) < 5:
        return None

    return [_tokenizer.BOS_TOKEN_ID] + tokens + [_tokenizer.EOS_TOKEN_ID]


def process_split(lines: list[str], split_name: str) -> list[list[int]]:
    """Process a split using multiprocessing."""
    logger.info(f"Processing {split_name}: {len(lines):,} lines...")

    num_workers = min(cpu_count(), 8)
    logger.info(f"  Using {num_workers} workers...")

    all_tokens: list[list[int]] = []
    chunk_size = 50_000

    with Pool(
        num_workers, initializer=init_worker, initargs=(str(TOKENIZER_PATH),)
    ) as pool:
        for i in range(0, len(lines), chunk_size):
            chunk = lines[i : i + chunk_size]
            results = pool.map(tokenize_prompt, chunk)

            for result in results:
                if result is not None:
                    all_tokens.append(result)

            logger.info(
                f"    Processed {min(i + chunk_size, len(lines)):,}/{len(lines):,}"
            )

    logger.info(f"  {split_name}: {len(all_tokens):,} valid examples")
    return all_tokens


def main() -> None:
    logger.info("=" * 60)
    logger.info("Pre-tokenizing Prompts for SFT (per-example)")
    logger.info("=" * 60)

    train_file = DATA_DIR / "train.jsonl"
    val_file = DATA_DIR / "val.jsonl"

    if not train_file.exists():
        logger.error(f"Training data not found at {train_file}")
        logger.error("Run download_autocomplete_data.py first.")
        sys.exit(1)

    if not TOKENIZER_PATH.exists():
        logger.error(f"Tokenizer not found at {TOKENIZER_PATH}")
        logger.error("Run train_autocomplete_tokenizer.py first.")
        sys.exit(1)

    # Load data
    with open(train_file, "r", encoding="utf-8") as f:
        train_lines = f.readlines()
    with open(val_file, "r", encoding="utf-8") as f:
        val_lines = f.readlines()

    logger.info(f"Loaded {len(train_lines):,} train, {len(val_lines):,} val lines")

    # Process
    train_tokens = process_split(train_lines, "train")
    val_tokens = process_split(val_lines, "val")

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving to {OUTPUT_DIR}...")
    torch.save({"tokens": train_tokens}, OUTPUT_DIR / "train.pt")
    torch.save({"tokens": val_tokens}, OUTPUT_DIR / "val.pt")

    # Stats
    train_total = sum(len(t) for t in train_tokens)
    val_total = sum(len(t) for t in val_tokens)
    avg_len = train_total / len(train_tokens) if train_tokens else 0

    logger.info(f"Train: {len(train_tokens):,} examples, {train_total:,} tokens")
    logger.info(f"Val: {len(val_tokens):,} examples, {val_total:,} tokens")
    logger.info(f"Avg tokens per example: {avg_len:.1f}")

    # Verify a sample
    tokenizer = HFTokenizer(str(TOKENIZER_PATH))
    for i in range(min(3, len(train_tokens))):
        decoded = tokenizer.decode(train_tokens[i], skip_special_tokens=True)
        logger.info(f"  Sample {i + 1}: {decoded[:150]}...")

    logger.info("Pre-tokenization complete!")


if __name__ == "__main__":
    main()
