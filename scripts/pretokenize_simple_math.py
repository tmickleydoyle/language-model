#!/usr/bin/env python3
"""Pre-tokenize simple math data with loss masks.

Creates token sequences with masks indicating which tokens should contribute to loss.
Only output tokens (after ### Response:) contribute to loss.
"""

import json
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.tokenizer_hf import HFTokenizer

DATA_DIR = PROJECT_ROOT / "data" / "simple_math"
TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_instruct"
OUTPUT_DIR = PROJECT_ROOT / "data" / "tokenized_simple_math"

# Global tokenizer for multiprocessing
_tokenizer = None


def init_worker(tokenizer_path: str):
    """Initialize tokenizer in each worker."""
    global _tokenizer
    _tokenizer = HFTokenizer(tokenizer_path)


def format_and_tokenize(example: dict) -> tuple:
    """Format example and return tokens with loss mask.

    Returns:
        (tokens, loss_mask) where loss_mask is 1 for output tokens, 0 otherwise
    """
    global _tokenizer

    instruction = example.get("instruction", "")
    output = example.get("output", "")

    prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"

    prompt_tokens = _tokenizer.encode(prompt)
    output_tokens = _tokenizer.encode(output)

    # Combine with BOS/EOS
    tokens = (
        [_tokenizer.BOS_TOKEN_ID]
        + prompt_tokens
        + output_tokens
        + [_tokenizer.EOS_TOKEN_ID]
    )

    # Loss mask: 0 for BOS + prompt, 1 for output + EOS
    loss_mask = [0] * (1 + len(prompt_tokens)) + [1] * (len(output_tokens) + 1)

    return tokens, loss_mask


def process_example(line: str) -> tuple:
    """Process a single example line."""
    try:
        example = json.loads(line.strip())
        return format_and_tokenize(example)
    except Exception:
        return None, None


def main():
    print("Pre-tokenizing simple math data with loss masks...")

    # Load training data
    train_file = DATA_DIR / "train.jsonl"
    print(f"Loading data from {train_file}...")
    with open(train_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    print(f"Loaded {len(lines):,} examples")

    # Split into train/val (90/10)
    split_idx = int(len(lines) * 0.9)
    train_lines = lines[:split_idx]
    val_lines = lines[split_idx:]
    print(f"Train: {len(train_lines):,}, Val: {len(val_lines):,}")

    num_workers = cpu_count()

    # Process training data
    print("\nProcessing training data...")
    with Pool(
        num_workers, initializer=init_worker, initargs=(str(TOKENIZER_PATH),)
    ) as pool:
        results = []
        chunk_size = 10000
        for i in range(0, len(train_lines), chunk_size):
            chunk = train_lines[i : i + chunk_size]
            chunk_results = pool.map(process_example, chunk)
            results.extend(chunk_results)
            print(
                f"  Processed {min(i + chunk_size, len(train_lines)):,}/{len(train_lines):,}"
            )

    train_tokens = []
    train_masks = []
    for tokens, mask in results:
        if tokens is not None:
            train_tokens.append(tokens)
            train_masks.append(mask)

    print(f"Training examples: {len(train_tokens):,}")

    # Process validation data
    print("\nProcessing validation data...")
    with Pool(
        num_workers, initializer=init_worker, initargs=(str(TOKENIZER_PATH),)
    ) as pool:
        results = pool.map(process_example, val_lines)

    val_tokens = []
    val_masks = []
    for tokens, mask in results:
        if tokens is not None:
            val_tokens.append(tokens)
            val_masks.append(mask)

    print(f"Validation examples: {len(val_tokens):,}")

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving to {OUTPUT_DIR}...")
    torch.save({"tokens": train_tokens, "masks": train_masks}, OUTPUT_DIR / "train.pt")
    torch.save({"tokens": val_tokens, "masks": val_masks}, OUTPUT_DIR / "val.pt")

    # Stats
    train_total_tokens = sum(len(t) for t in train_tokens)
    val_total_tokens = sum(len(t) for t in val_tokens)
    train_output_tokens = sum(sum(m) for m in train_masks)

    avg_seq_len = train_total_tokens / max(1, len(train_tokens))

    print("\nStats:")
    print(f"  Train: {len(train_tokens):,} examples, {train_total_tokens:,} tokens")
    print(f"  Val: {len(val_tokens):,} examples, {val_total_tokens:,} tokens")
    print(
        f"  Output tokens (for loss): {train_output_tokens:,} ({100*train_output_tokens/train_total_tokens:.1f}%)"
    )
    print(f"  Avg sequence length: {avg_seq_len:.1f} tokens")


if __name__ == "__main__":
    main()
