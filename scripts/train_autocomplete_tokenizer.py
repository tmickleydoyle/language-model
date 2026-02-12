#!/usr/bin/env python3
"""Train a 16K BPE tokenizer on the autocomplete dataset.

Trains using HuggingFace tokenizers library with ByteLevel BPE.
Special tokens: <pad>=0, <unk>=1, <bos>=2, <eos>=3.

Output: models/tokenizer_autocomplete/tokenizer.json
"""

import argparse
import json
import logging
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "autocomplete"
OUTPUT_DIR = PROJECT_ROOT / "models" / "tokenizer_autocomplete"

SPECIAL_TOKENS = [
    "<pad>",  # 0
    "<unk>",  # 1
    "<bos>",  # 2
    "<eos>",  # 3
]


def jsonl_text_iterator(file_paths: list[str]):
    """Yield text values from JSONL files."""
    for path in file_paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)["text"]


TEST_PROMPTS = [
    "Write a function that validates user input",
    "Refactor the authentication module to use JWT tokens",
    "Add unit tests for the payment processing service",
    "Fix the bug where the API returns 500 when the database is down",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train autocomplete BPE tokenizer")
    parser.add_argument("--vocab-size", type=int, default=16000)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()

    train_file = DATA_DIR / "train.jsonl"
    if not train_file.exists():
        logger.error(f"Training data not found at {train_file}")
        logger.error("Run download_autocomplete_data.py first.")
        return

    logger.info(f"Training {args.vocab_size}-vocab BPE tokenizer")

    # Initialize tokenizer
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
        min_frequency=args.min_frequency,
    )

    # Train on the autocomplete data
    training_files = [str(train_file)]
    val_file = DATA_DIR / "val.jsonl"
    if val_file.exists():
        training_files.append(str(val_file))

    logger.info(f"Training on {len(training_files)} file(s)...")
    tokenizer.train_from_iterator(jsonl_text_iterator(training_files), trainer)

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer_path = OUTPUT_DIR / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    logger.info(f"Tokenizer saved to {tokenizer_path}")
    logger.info(f"Vocabulary size: {tokenizer.get_vocab_size()}")

    # Verify special tokens
    vocab = tokenizer.get_vocab()
    logger.info("Special tokens:")
    for token in SPECIAL_TOKENS:
        token_id = vocab.get(token, "MISSING")
        logger.info(f"  {token} -> {token_id}")

    # Test encode/decode roundtrip
    logger.info("Encode/decode tests:")
    for prompt in TEST_PROMPTS:
        encoded = tokenizer.encode(prompt)
        decoded = tokenizer.decode(encoded.ids)
        logger.info(f"  [{len(encoded.ids):3d} tokens] {prompt[:60]}")
        logger.info(f"             -> {decoded[:60]}")

    logger.info("Tokenizer training complete!")


if __name__ == "__main__":
    main()
