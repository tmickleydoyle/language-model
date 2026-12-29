#!/usr/bin/env python3
"""Train a 16K BPE tokenizer on the training text.

Trains using HuggingFace tokenizers library with ByteLevel BPE.
Special tokens: <pad>=0, <unk>=1, <bos>=2, <eos>=3. With --code-tokens the
tokens of a code model follow them (fill-in-the-middle, file markers, chat
turns, tool calls and some reserved ones).

Output: models/tokenizer_autocomplete_16k/tokenizer.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.tokenizer_hf import CODE_SPECIAL_TOKENS
from scripts.paths import AUTOCOMPLETE_TOKENIZER, AUTOCOMPLETE_VOCAB_SIZE

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

DATA_DIR = PROJECT_ROOT / "data" / "autocomplete"
OUTPUT_DIR = AUTOCOMPLETE_TOKENIZER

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
    parser.add_argument("--vocab-size", type=int, default=AUTOCOMPLETE_VOCAB_SIZE)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--code-tokens",
        action="store_true",
        help="Add the special tokens of a code model (see pretokenize_code.py)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing tokenizer. Models trained with it stop working.",
    )
    args = parser.parse_args()

    if (args.output_dir / "tokenizer.json").exists() and not args.overwrite:
        logger.error(f"{args.output_dir} already holds a tokenizer.")
        logger.error(
            "Models trained with it need it. Pass --output-dir to write a new "
            "one elsewhere, or --overwrite to replace it."
        )
        sys.exit(1)

    train_file = args.data_dir / "train.jsonl"
    if not train_file.exists():
        logger.error(f"Training data not found at {train_file}")
        logger.error("Run one of the download scripts first.")
        sys.exit(1)

    logger.info(f"Training {args.vocab_size}-vocab BPE tokenizer")

    # Initialize tokenizer
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    special_tokens = SPECIAL_TOKENS + (CODE_SPECIAL_TOKENS if args.code_tokens else [])
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=special_tokens,
        # All 256 bytes, so text with characters the corpus never used still
        # encodes instead of losing them.
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
        min_frequency=args.min_frequency,
    )

    training_files = [str(train_file)]
    val_file = args.data_dir / "val.jsonl"
    if val_file.exists():
        training_files.append(str(val_file))

    logger.info(f"Training on {len(training_files)} file(s)...")
    tokenizer.train_from_iterator(jsonl_text_iterator(training_files), trainer)

    # Save
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = args.output_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    logger.info(f"Tokenizer saved to {tokenizer_path}")
    logger.info(f"Vocabulary size: {tokenizer.get_vocab_size()}")

    # Verify special tokens
    vocab = tokenizer.get_vocab()
    logger.info("Special tokens:")
    for token in special_tokens:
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
