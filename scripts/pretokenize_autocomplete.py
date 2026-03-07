#!/usr/bin/env python3
"""Pre-tokenize autocomplete data into continuous token sequences.

Tokenizes each prompt as [BOS] + tokens + [EOS] and concatenates them
into a single long sequence for efficient causal LM training.
Saves as .pt files for fast loading.

Output: data/tokenized_autocomplete/{train,val}.pt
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
OUTPUT_DIR = PROJECT_ROOT / "data" / "tokenized_autocomplete"

MAX_TOKENS_PER_PROMPT = 2046

# Global tokenizer for multiprocessing workers
_tokenizer = None


def init_worker(tokenizer_path: str) -> None:
    """Initialize tokenizer in each worker process."""
    global _tokenizer
    _tokenizer = HFTokenizer(tokenizer_path)


def tokenize_prompt(line: str) -> list[int]:
    """Parse a JSONL line and tokenize the prompt into [BOS] + tokens + [EOS]."""
    global _tokenizer

    line = line.strip()
    if not line:
        return []

    text = json.loads(line)["text"]
    if not text:
        return []

    tokens = _tokenizer.encode(text)

    # Truncate if too long (reserve 2 for BOS/EOS)
    if len(tokens) > MAX_TOKENS_PER_PROMPT - 2:
        tokens = tokens[: MAX_TOKENS_PER_PROMPT - 2]

    return [_tokenizer.BOS_TOKEN_ID] + tokens + [_tokenizer.EOS_TOKEN_ID]


def process_file(input_path: Path, split_name: str) -> list[int]:
    """Process a text file into a concatenated token sequence."""
    logger.info(f"Processing {split_name} data from {input_path}...")

    with open(input_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    logger.info(f"  Loaded {len(lines):,} prompts")

    num_workers = min(cpu_count(), 8)
    logger.info(f"  Using {num_workers} workers...")

    all_tokens: list[int] = []
    chunk_size = 50000

    pool_args = (str(TOKENIZER_PATH),)
    with Pool(num_workers, initializer=init_worker, initargs=pool_args) as pool:
        for i in range(0, len(lines), chunk_size):
            chunk = lines[i : i + chunk_size]
            results = pool.map(tokenize_prompt, chunk)

            for tokens in results:
                if tokens:
                    all_tokens.extend(tokens)

            logger.info(
                f"    Processed {min(i + chunk_size, len(lines)):,}/{len(lines):,}"
            )

    logger.info(f"  Total tokens: {len(all_tokens):,}")
    return all_tokens


def main() -> None:
    logger.info("=" * 60)
    logger.info("Pre-tokenizing Autocomplete Data")
    logger.info("=" * 60)

    # Verify inputs exist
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

    # Process train and val
    train_tokens = process_file(train_file, "train")
    val_tokens = process_file(val_file, "val")

    # Save as .pt
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving to {OUTPUT_DIR}...")
    torch.save(
        {"tokens": torch.tensor(train_tokens, dtype=torch.long)},
        OUTPUT_DIR / "train.pt",
    )
    torch.save(
        {"tokens": torch.tensor(val_tokens, dtype=torch.long)},
        OUTPUT_DIR / "val.pt",
    )

    # Stats
    logger.info(f"Train: {len(train_tokens):,} tokens")
    logger.info(f"Val:   {len(val_tokens):,} tokens")
    logger.info(f"Max tokens per prompt: {MAX_TOKENS_PER_PROMPT}")

    # Verify a sample
    tokenizer = HFTokenizer(str(TOKENIZER_PATH))
    sample_end = min(50, len(train_tokens))
    sample_ids = train_tokens[:sample_end]
    decoded = tokenizer.decode(sample_ids, skip_special_tokens=True)
    logger.info(f"Sample decoded text: {decoded[:200]}...")

    logger.info("Pre-tokenization complete!")


if __name__ == "__main__":
    main()
