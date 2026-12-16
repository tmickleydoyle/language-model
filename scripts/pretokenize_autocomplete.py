#!/usr/bin/env python3
"""Pre-tokenize autocomplete data into flat binary token files.

Tokenizes each prompt as [BOS] + tokens + [EOS] and appends it to one long
sequence per split. Prompts are streamed from disk and written as they are
tokenized, so memory use does not depend on corpus size.

Output: data/tokenized_autocomplete/{train,val}.bin and meta.json
(use --data-dir and --output-dir for another corpus)
"""

import argparse
import json
import logging
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.token_dataset import (  # noqa: E402
    TokenFileWriter,
    token_dtype,
    write_meta,
)
from src.tokenizer_hf import HFTokenizer  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

DATA_DIR = PROJECT_ROOT / "data" / "autocomplete"
# 16k, not the 24k tokenizer_autocomplete. At 384 embedding dims a 24k vocab
# spends 9.2M params on the embedding table vs 6.1M for 16k -- a third of a 22M
# model -- while costing only 2.3% more tokens (4.13 vs 4.23 chars/token,
# measured on 20k prompts of the real corpus). This is also the tokenizer
# already deployed in prompt-router/public/, so no redeploy is needed.
TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_autocomplete_16k"
OUTPUT_DIR = PROJECT_ROOT / "data" / "tokenized_autocomplete"

MAX_TOKENS_PER_PROMPT = 2046
LOG_EVERY_PROMPTS = 500_000

# Global tokenizer for multiprocessing workers
_tokenizer = None


def init_worker(tokenizer_path: str) -> None:
    """Initialize tokenizer in each worker process."""
    global _tokenizer
    _tokenizer = HFTokenizer(tokenizer_path)


def tokenize_prompt(line: str) -> list[int]:
    """Parse a JSONL line and tokenize the prompt into [BOS] + tokens + [EOS]."""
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


def process_file(
    input_path: Path, output_path: Path, tokenizer_path: Path, vocab_size: int
) -> int:
    """Tokenize a JSONL file into a binary token file; returns the token count."""
    logger.info(f"Processing {input_path} -> {output_path}")

    num_workers = min(cpu_count(), 8)
    logger.info(f"  Using {num_workers} workers...")

    with open(input_path, "r", encoding="utf-8") as lines, Pool(
        num_workers, initializer=init_worker, initargs=(str(tokenizer_path),)
    ) as pool, TokenFileWriter(output_path, vocab_size) as writer:
        prompts = pool.imap(tokenize_prompt, lines, chunksize=2000)
        for num_prompts, tokens in enumerate(prompts, start=1):
            writer.write(tokens)
            if num_prompts % LOG_EVERY_PROMPTS == 0:
                logger.info(f"    {num_prompts:,} prompts, {writer.count:,} tokens")

    logger.info(f"  Total tokens: {writer.count:,}")
    return writer.count


def pretokenize(data_dir: Path, tokenizer_path: Path, output_dir: Path) -> None:
    """Tokenize ``train.jsonl`` and ``val.jsonl`` from ``data_dir`` into ``output_dir``."""
    train_file = data_dir / "train.jsonl"
    val_file = data_dir / "val.jsonl"

    if not train_file.exists():
        logger.error(f"Training data not found at {train_file}")
        logger.error("Run download_autocomplete_data.py first.")
        sys.exit(1)

    if not tokenizer_path.exists():
        logger.error(f"Tokenizer not found at {tokenizer_path}")
        logger.error("Run train_autocomplete_tokenizer.py first.")
        sys.exit(1)

    tokenizer = HFTokenizer(str(tokenizer_path))
    vocab_size = tokenizer.vocab_size

    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {
        "train": process_file(
            train_file, output_dir / "train.bin", tokenizer_path, vocab_size
        ),
        "val": process_file(
            val_file, output_dir / "val.bin", tokenizer_path, vocab_size
        ),
    }
    write_meta(output_dir, vocab_size, counts)

    logger.info(f"Train: {counts['train']:,} tokens")
    logger.info(f"Val:   {counts['val']:,} tokens")
    logger.info(f"Max tokens per prompt: {MAX_TOKENS_PER_PROMPT}")
    logger.info(f"Saved to {output_dir}")

    # Verify a sample
    sample_ids = np.fromfile(
        output_dir / "train.bin", dtype=token_dtype(vocab_size), count=50
    ).tolist()
    decoded = tokenizer.decode(sample_ids, skip_special_tokens=True)
    logger.info(f"Sample decoded text: {decoded[:200]}...")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-tokenize autocomplete data")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Pre-tokenizing Autocomplete Data")
    logger.info("=" * 60)

    pretokenize(args.data_dir, TOKENIZER_PATH, args.output_dir)

    logger.info("Pre-tokenization complete!")


if __name__ == "__main__":
    main()
