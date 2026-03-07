"""Pre-tokenize prompt complexity data for regression training.

Converts labeled JSONL data into .pt files with token ID lists and
continuous composite scores for training. Uses multiprocessing for efficiency.
"""

import json
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.tokenizer_hf import HFTokenizer  # noqa: E402

# --- Paths ---
DATA_DIR = PROJECT_ROOT / "data" / "prompt_complexity"
TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_autocomplete"
OUTPUT_DIR = PROJECT_ROOT / "data" / "tokenized_prompt_complexity"
MAX_LENGTH = 512

# Thresholds for category buckets (used for stats reporting)
SMALL_MAX = 3.5
MEDIUM_MAX = 7.5

_tokenizer = None


def init_worker(tokenizer_path: str):
    """Initialize tokenizer in each worker process."""
    global _tokenizer
    _tokenizer = HFTokenizer(tokenizer_path)


def tokenize_example(line: str):
    """Tokenize a single JSONL line.

    Returns (tokens, composite_score) or (None, None) on failure.
    """
    try:
        data = json.loads(line)
        text = data["text"]
        score = float(data["composite_score"])

        tokens = [_tokenizer.BOS_TOKEN_ID] + _tokenizer.encode(text)

        # Truncate to leave room for EOS
        if len(tokens) > MAX_LENGTH - 1:
            tokens = tokens[: MAX_LENGTH - 1]

        tokens.append(_tokenizer.EOS_TOKEN_ID)
        return tokens, score
    except (json.JSONDecodeError, KeyError, ValueError):
        return None, None


def process_data(input_file: Path, split_name: str):
    """Tokenize all examples in a JSONL file using multiprocessing."""
    with open(input_file) as f:
        lines = [line.strip() for line in f if line.strip()]

    print(f"\n[{split_name}] Processing {len(lines)} examples...")

    num_workers = min(cpu_count(), 8)
    all_tokens = []
    all_scores = []

    chunk_size = 50_000
    with Pool(
        num_workers, initializer=init_worker, initargs=(str(TOKENIZER_PATH),)
    ) as pool:
        for i in range(0, len(lines), chunk_size):
            chunk = lines[i : i + chunk_size]
            results = pool.map(tokenize_example, chunk)

            for tokens, score in results:
                if tokens is not None:
                    all_tokens.append(tokens)
                    all_scores.append(score)

            print(
                f"  [{split_name}] Processed {min(i + chunk_size, len(lines))}/{len(lines)}"
            )

    print(f"  [{split_name}] {len(all_tokens)} examples tokenized successfully")
    return all_tokens, all_scores


def print_score_stats(scores: list[float], split_name: str):
    """Print score distribution statistics."""
    n = len(scores)
    if n == 0:
        return

    mean = sum(scores) / n
    variance = sum((s - mean) ** 2 for s in scores) / n
    std = variance**0.5
    sorted_scores = sorted(scores)

    print(
        f"  Score stats: mean={mean:.3f}, std={std:.3f}, "
        f"min={sorted_scores[0]:.3f}, max={sorted_scores[-1]:.3f}"
    )

    # Bucket distribution
    small = sum(1 for s in scores if s <= SMALL_MAX)
    medium = sum(1 for s in scores if SMALL_MAX < s <= MEDIUM_MAX)
    large = sum(1 for s in scores if s > MEDIUM_MAX)
    print(f"  Small  (<=  {SMALL_MAX}): {small} ({small / n * 100:.1f}%)")
    print(f"  Medium ({SMALL_MAX}-{MEDIUM_MAX}): {medium} ({medium / n * 100:.1f}%)")
    print(f"  Large  (>   {MEDIUM_MAX}): {large} ({large / n * 100:.1f}%)")


def main():
    # Load label map (kept for compatibility with downstream category reporting)
    label_map_path = DATA_DIR / "label_map.json"
    if not label_map_path.exists():
        print(
            f"Error: {label_map_path} not found. Run label_prompt_complexity.py first."
        )
        sys.exit(1)

    with open(label_map_path) as f:
        label_map = json.load(f)
    num_classes = len(label_map)
    print(f"Label map: {label_map} ({num_classes} classes)")

    # Validate tokenizer
    if not TOKENIZER_PATH.exists():
        print(f"Error: Tokenizer not found at {TOKENIZER_PATH}")
        sys.exit(1)

    # Process splits
    splits = [
        ("train.jsonl", "train", "train.pt"),
        ("val.jsonl", "val", "test.pt"),
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for input_name, split_name, output_name in splits:
        input_file = DATA_DIR / input_name
        if not input_file.exists():
            print(f"Warning: {input_file} not found, skipping {split_name}")
            continue

        tokens, scores = process_data(input_file, split_name)

        output_path = OUTPUT_DIR / output_name
        torch.save(
            {
                "tokens": tokens,
                "scores": scores,
                "label_map": label_map,
                "num_classes": num_classes,
                "max_length": MAX_LENGTH,
            },
            output_path,
        )
        print(f"  Saved {output_path} ({len(tokens)} examples)")

        # Print stats
        total_tokens = sum(len(t) for t in tokens)
        avg_len = total_tokens / len(tokens) if tokens else 0
        print(f"  Total tokens: {total_tokens:,}")
        print(f"  Avg sequence length: {avg_len:.1f}")

        print_score_stats(scores, split_name)

    print("\nDone!")


if __name__ == "__main__":
    main()
