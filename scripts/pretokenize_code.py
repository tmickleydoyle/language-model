#!/usr/bin/env python3
"""Encode a code corpus as the samples a code model is trained on.

Every file becomes either a fill-in-the-middle sample or part of its
repository's files; every commit also becomes an edit sample (see
language_model/data/code_samples.py). The samples are written end to end,
together with an index of where a training window may start: at the first
token of a sample, and every --stride tokens inside a repository's files. A
fill-in-the-middle or edit sample is therefore always read from its beginning.

Output: data/tokenized_code/{train,val}.bin, {train,val}.idx and meta.json
(use --data-dir and --output-dir for another corpus)
"""

import argparse
import itertools
import json
import logging
import random
import sys
from collections import Counter
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.data.code_samples import samples_from_records
from language_model.data.token_dataset import (
    TokenFileWriter,
    write_meta,
    write_window_starts,
)
from language_model.tokenizer_hf import HFTokenizer
from scripts.paths import CODE_DATA, CODE_TOKENIZER, CODE_TOKENS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Files of one repository written out as one sequence, at most
MAX_FILES_PER_SAMPLE = 64
LOG_EVERY_GROUPS = 20_000

# Set in each worker process
_tokenizer: Optional[HFTokenizer] = None
_settings: Dict[str, Any] = {}


def init_worker(tokenizer_path: str, settings: Dict[str, Any]) -> None:
    """Load the tokenizer in a worker process."""
    global _tokenizer, _settings
    _tokenizer = HFTokenizer(tokenizer_path)
    _settings = settings


def repository_groups(path: Path) -> Iterator[Tuple[int, List[Dict[str, Any]]]]:
    """Consecutive records of the same repository, numbered."""
    with open(path, "r", encoding="utf-8") as lines:
        records = (json.loads(line) for line in lines if line.strip())
        number = 0
        for _, group in itertools.groupby(records, key=lambda r: r.get("repo")):
            files = list(group)
            for start in range(0, len(files), MAX_FILES_PER_SAMPLE):
                yield number, files[start : start + MAX_FILES_PER_SAMPLE]
                number += 1


def build_samples(
    group: Tuple[int, List[Dict[str, Any]]],
) -> List[Tuple[str, List[int]]]:
    """The samples of one group of records, as (kind, tokens)."""
    number, records = group
    assert _tokenizer is not None
    # Seeded per group: the result does not depend on which worker gets it.
    rng = random.Random(_settings["seed"] * 1_000_003 + number)
    samples = samples_from_records(
        _tokenizer,
        records,
        rng,
        _settings["max_tokens"],
        _settings["infill_rate"],
        _settings["edit_rate"],
    )
    return [(sample.kind, sample.tokens) for sample in samples]


def process_file(
    input_path: Path,
    output_dir: Path,
    split: str,
    tokenizer_path: Path,
    vocab_size: int,
    settings: Dict[str, Any],
) -> Tuple[int, int]:
    """Encode one split; returns its numbers of tokens and of window starts."""
    logger.info(f"Processing {input_path}")
    starts: List[int] = []
    tokens_of: Counter = Counter()
    samples_of: Counter = Counter()

    with (
        Pool(
            min(cpu_count(), 8),
            initializer=init_worker,
            initargs=(str(tokenizer_path), settings),
        ) as pool,
        TokenFileWriter(output_dir / f"{split}.bin", vocab_size) as writer,
    ):
        groups = pool.imap(build_samples, repository_groups(input_path), chunksize=16)
        for number, samples in enumerate(groups, start=1):
            for kind, tokens in samples:
                start = writer.count
                writer.write(tokens)
                starts.append(start)
                if kind == "files":
                    starts.extend(
                        range(
                            start + settings["stride"], writer.count, settings["stride"]
                        )
                    )
                tokens_of[kind] += len(tokens)
                samples_of[kind] += 1
            if number % LOG_EVERY_GROUPS == 0:
                logger.info(f"    {number:,} groups, {writer.count:,} tokens")

    write_window_starts(output_dir, split, starts)
    for kind in sorted(tokens_of):
        logger.info(
            f"  {kind}: {samples_of[kind]:,} samples, {tokens_of[kind]:,} tokens "
            f"({tokens_of[kind] / writer.count:.0%})"
        )
    logger.info(f"  Total: {writer.count:,} tokens, {len(starts):,} window starts")
    return writer.count, len(starts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Encode a code corpus as training samples"
    )
    parser.add_argument("--data-dir", type=Path, default=CODE_DATA)
    parser.add_argument("--output-dir", type=Path, default=CODE_TOKENS)
    parser.add_argument("--tokenizer", type=Path, default=CODE_TOKENIZER)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Longest fill-in-the-middle or edit sample. Train with a context "
        "(--block-size) at least this long, or the end of a sample is never read.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Tokens between window starts inside a repository's files "
        "(default: --max-tokens, so that files are read about as often per "
        "token as the other samples, which have one start each)",
    )
    parser.add_argument(
        "--infill-rate",
        type=float,
        default=0.5,
        help="Share of files that are cut into fill-in-the-middle samples",
    )
    parser.add_argument(
        "--edit-rate",
        type=float,
        default=1.0,
        help="Share of commits that become an edit sample. With a long context "
        "most commits fit, and edits can crowd out everything else.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for split in ("train", "val"):
        if not (args.data_dir / f"{split}.jsonl").exists():
            logger.error(f"Need train.jsonl and val.jsonl in {args.data_dir}")
            logger.error("Run download_code_data.py first.")
            sys.exit(1)
    if not args.tokenizer.exists():
        logger.error(f"Tokenizer not found at {args.tokenizer}")
        logger.error("Run train_autocomplete_tokenizer.py --code-tokens first.")
        sys.exit(1)

    tokenizer = HFTokenizer(str(args.tokenizer))
    if not tokenizer.has_code_tokens:
        logger.error(f"The tokenizer at {args.tokenizer} has no code tokens.")
        logger.error("Train one with train_autocomplete_tokenizer.py --code-tokens.")
        sys.exit(1)

    settings = {
        "max_tokens": args.max_tokens,
        "infill_rate": args.infill_rate,
        "edit_rate": args.edit_rate,
        "stride": args.stride or args.max_tokens,
        "seed": args.seed,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokens, starts = {}, {}
    for split in ("train", "val"):
        tokens[split], starts[split] = process_file(
            args.data_dir / f"{split}.jsonl",
            args.output_dir,
            split,
            args.tokenizer,
            tokenizer.vocab_size,
            settings,
        )
    write_meta(
        args.output_dir, tokenizer.vocab_size, tokens, tokenizer.fingerprint, starts
    )
    logger.info(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
