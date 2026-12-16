#!/usr/bin/env python3
"""Download and prepare coding prompts for autocomplete training.

Sources:
1. Modotte/CodeX-7M-Non-Thinking — coding prompts (capped at 1.5M, streamed)
2. Supplemental curated datasets (MBPP, HumanEval, CodeSearchNet, etc.)

Target: ~2M prompts after filtering and deduplication.

Outputs deduplicated, cleaned text to data/autocomplete/train.jsonl and val.jsonl (90/10).
"""

import argparse
import hashlib
import json
import logging
import random
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import load_dataset  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OUTPUT_DIR = PROJECT_ROOT / "data" / "autocomplete"
CACHE_DIR = OUTPUT_DIR / "cache"
VAL_RATIO = 0.10
RANDOM_SEED = 42
# Raised for the token-packing run: the goal is maximum unique tokens, so the
# cap is now a safety rail rather than a budget (previously 2M, which was
# actually binding and threw away real data).
MAX_PROMPTS = 20_000_000
CODEX_7M_LIMIT = 7_000_000  # full source; was 1.5M of ~7M rows

# Text validation thresholds
MIN_LENGTH = 10
# Was 1500, which dropped 2.4% of prompts -- and the longest, most token-dense
# ones. 4000 chars is ~1000 tokens, still well under the 2046-token cap that
# pretokenize_autocomplete.py applies.
MAX_CHAR_LENGTH = 4000
MIN_ASCII_RATIO = 0.85

# Patterns to strip from text
CLEANING_PATTERNS = [
    (re.compile(r"<[^>]+>"), ""),  # HTML tags
    (re.compile(r"^#{1,6}\s+", re.MULTILINE), ""),  # Markdown headers
    (re.compile(r"\*{1,3}([^*]+)\*{1,3}"), r"\1"),  # Bold/italic
    (re.compile(r"```[\s\S]*?```"), ""),  # Code blocks
    (re.compile(r"`([^`]+)`"), r"\1"),  # Inline code
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),  # Markdown links
    (re.compile(r"\r\n"), "\n"),  # Normalize line endings
    (re.compile(r"\n{3,}"), "\n\n"),  # Collapse blank lines
    (re.compile(r"[ \t]{2,}"), " "),  # Collapse spaces
]


def clean_text(text: str) -> str:
    """Remove formatting artifacts and normalize whitespace."""
    for pattern, replacement in CLEANING_PATTERNS:
        text = pattern.sub(replacement, text)
    return text.strip()


def is_valid_text(text: str) -> bool:
    """Filter out invalid, non-English, or annotation-dominated texts."""
    if len(text) < MIN_LENGTH:
        return False
    if len(text) > MAX_CHAR_LENGTH:
        return False
    ascii_count = sum(1 for c in text if ord(c) < 128)
    if ascii_count / len(text) < MIN_ASCII_RATIO:
        return False
    # Backstop for docblocks reaching us from any source, not just CodeSearchNet:
    # if a quarter or more of the lines are @param/@return-style annotations,
    # this is API documentation rather than a prompt.
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 4:
        annotated = sum(1 for ln in lines if ANNOTATION_LINE.match(ln))
        if annotated / len(lines) >= 0.25:
            return False
    return True


def text_hash(text: str) -> str:
    """Compute MD5 hash for deduplication."""
    return hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()


def deduplicate(texts: list[str]) -> list[str]:
    """Remove exact duplicates using MD5 hashing."""
    seen: set[str] = set()
    unique: list[str] = []
    for text in texts:
        h = text_hash(text)
        if h not in seen:
            seen.add(h)
            unique.append(text)
    return unique


# ---------------------------------------------------------------------------
# Per-dataset caching
# ---------------------------------------------------------------------------


def load_or_cache(name: str, loader_fn) -> list[str]:
    """Load dataset from cache if available, otherwise download and cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{name}.jsonl"

    if cache_path.exists() and cache_path.stat().st_size > 0:
        logger.info(f"Loading {name} from cache: {cache_path}")
        texts = []
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                texts.append(json.loads(line)["text"])
        logger.info(f"  Loaded {len(texts):,} texts from cache")
        return texts

    texts = loader_fn()

    if texts:
        with open(cache_path, "w", encoding="utf-8") as f:
            for t in texts:
                f.write(json.dumps({"text": t}) + "\n")
        logger.info(f"  Cached {len(texts):,} texts to {cache_path}")

    return texts


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------


def load_codex_7m() -> list[str]:
    """Load Modotte/CodeX-7M-Non-Thinking input column (capped at CODEX_7M_LIMIT)."""
    logger.info(
        f"Loading Modotte/CodeX-7M-Non-Thinking (streaming, limit={CODEX_7M_LIMIT:,})..."
    )
    try:
        ds = load_dataset(
            "Modotte/CodeX-7M-Non-Thinking", split="train", streaming=True
        )
    except Exception as e:
        logger.warning(f"Failed to load CodeX-7M-Non-Thinking: {e}")
        return []

    texts = []
    for i, row in enumerate(ds):
        value = row.get("input", "")
        if isinstance(value, str) and len(value.strip()) > MIN_LENGTH:
            texts.append(value.strip())

        if len(texts) >= CODEX_7M_LIMIT:
            logger.info(f"  Reached {CODEX_7M_LIMIT:,} limit, stopping early")
            break

        if (i + 1) % 500_000 == 0:
            logger.info(
                f"  Processed {i + 1:,} rows, accepted {len(texts):,} so far..."
            )

    logger.info(f"  Extracted {len(texts):,} texts from CodeX-7M-Non-Thinking")
    return texts


def load_ethanker_agentic() -> list[str]:
    """Load ethanker/agentic_coding_dataset instructions."""
    logger.info("Loading ethanker/agentic_coding_dataset...")
    try:
        ds = load_dataset("ethanker/agentic_coding_dataset", split="train")
    except Exception as e:
        logger.warning(f"Failed to load agentic_coding_dataset: {e}")
        return []

    texts = []
    for row in ds:
        value = row.get("instruction", "")
        if isinstance(value, str) and len(value.strip()) > MIN_LENGTH:
            texts.append(value.strip())

    logger.info(f"  Extracted {len(texts):,} texts from agentic_coding_dataset")
    return texts


def load_mbpp() -> list[str]:
    """Load MBPP hand-written Python problem descriptions."""
    logger.info("Loading google-research-datasets/mbpp...")
    try:
        ds = load_dataset("google-research-datasets/mbpp", "full", split="train")
    except Exception as e:
        logger.warning(f"Failed to load MBPP: {e}")
        return []

    texts = []
    for row in ds:
        value = row.get("text", "")
        if isinstance(value, str) and len(value.strip()) > MIN_LENGTH:
            texts.append(value.strip())

    logger.info(f"  Extracted {len(texts):,} texts from MBPP")
    return texts


def load_humaneval() -> list[str]:
    """Load HumanEval problem docstrings."""
    logger.info("Loading openai/openai_humaneval...")
    try:
        ds = load_dataset("openai/openai_humaneval", split="test")
    except Exception as e:
        logger.warning(f"Failed to load HumanEval: {e}")
        return []

    texts = []
    for row in ds:
        value = row.get("prompt", "")
        if isinstance(value, str) and len(value.strip()) > MIN_LENGTH:
            # Extract just the docstring content if present
            stripped = value.strip()
            texts.append(stripped)

    logger.info(f"  Extracted {len(texts):,} texts from HumanEval")
    return texts


# Docblock annotation lines: PHPDoc/Javadoc (@param, @return, ...), reST
# (:param:, :returns:), and Go/JS variants. CodeSearchNet docstrings are API
# documentation, so they carry these tails; a prompt-autocomplete model trained
# on them learns to answer "Add unit tests for" with a wall of "@param string
# $input". Keep the prose description, drop the annotation block.
ANNOTATION_LINE = re.compile(
    r"^\s*(?:[@\\](?:param|returns?|throws|exception|var|type|deprecated|since"
    r"|author|see|link|example|api|access|package|category|license|copyright)"
    r"\b|:(?:param|returns?|rtype|raises|type)\b)",
    re.IGNORECASE,
)

MIN_DOCSTRING_PROSE = 40


def strip_annotations(text: str) -> str:
    """Truncate a docstring at its first annotation line."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if ANNOTATION_LINE.match(line):
            return "\n".join(lines[:i]).strip()
    return text.strip()


def load_code_search_net() -> list[str]:
    """Load CodeSearchNet function docstrings across all six languages.

    Previously python-only. The other five roughly quintuple the yield and widen
    programming-language coverage, which is the kind of breadth this corpus is
    otherwise thin on -- but PHP and Java docblocks are annotation-dense, so the
    prose description is kept and the annotation tail discarded.
    """
    languages = ["python", "java", "go", "javascript", "php", "ruby"]
    texts: list[str] = []
    dropped_short = 0

    for lang in languages:
        logger.info(f"Loading code_search_net ({lang})...")
        try:
            ds = load_dataset("code_search_net", lang, split="train")
        except Exception as e:
            logger.warning(f"  Failed to load CodeSearchNet/{lang}: {e}")
            continue

        before = len(texts)
        for row in ds:
            value = row.get("func_documentation_string", "")
            if not isinstance(value, str):
                continue
            prose = strip_annotations(value)
            # Once the annotations are gone many docstrings are a stub like
            # "Get the name." -- too short to be a useful training prompt.
            if len(prose) < MIN_DOCSTRING_PROSE:
                dropped_short += 1
                continue
            texts.append(prose)
        logger.info(f"  {lang}: {len(texts) - before:,} texts")

    logger.info(
        f"  Extracted {len(texts):,} texts from CodeSearchNet (all languages); "
        f"dropped {dropped_short:,} with <{MIN_DOCSTRING_PROSE} chars of prose"
    )
    return texts


def load_difficulty_seed_code() -> list[str]:
    """Load problem statements from base_get_difficulty_seed_code.

    Extracts the ``problem`` column (all difficulty levels) and truncates to
    MAX_CHAR_LENGTH so it fits the existing model's constraints.
    """
    logger.info("Loading mlfoundations-dev/base_get_difficulty_seed_code...")
    try:
        ds = load_dataset(
            "mlfoundations-dev/base_get_difficulty_seed_code", split="train"
        )
    except Exception as e:
        logger.warning(f"Failed to load base_get_difficulty_seed_code: {e}")
        return []

    texts = []
    for row in ds:
        value = row.get("problem", "")
        if isinstance(value, str) and len(value.strip()) > MIN_LENGTH:
            texts.append(value.strip()[:MAX_CHAR_LENGTH])

    logger.info(f"  Extracted {len(texts):,} texts from base_get_difficulty_seed_code")
    return texts


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def log_dataset_summary(texts: list[str], label: str) -> None:
    """Log length distribution stats for a list of texts."""
    if not texts:
        logger.info(f"  {label}: 0 texts")
        return
    lengths = sorted(len(t) for t in texts)
    logger.info(
        f"  {label}: {len(lengths):,} texts, "
        f"len min={lengths[0]} p25={lengths[len(lengths) // 4]} "
        f"median={lengths[len(lengths) // 2]} p75={lengths[3 * len(lengths) // 4]} "
        f"max={lengths[-1]}"
    )


def main(dry_run: bool = False) -> None:
    """Download, quality-filter, clean, deduplicate, and split datasets."""
    mode = "DRY RUN — stats only" if dry_run else "Full Run"
    logger.info("=" * 60)
    logger.info(f"Autocomplete Dataset Download & Preparation ({mode})")
    logger.info("=" * 60)

    random.seed(RANDOM_SEED)

    # Collect texts from all sources
    all_texts: list[str] = []

    # Cache keys embed the parameters that change what a loader returns, so
    # raising a limit or adding a language regenerates that source instead of
    # silently reusing a stale cache built under the old settings.
    #
    # Primary: CodeX-7M coding prompts (largest source, capped)
    all_texts.extend(load_or_cache(f"codex_7m_{CODEX_7M_LIMIT}", load_codex_7m))

    # Supplemental curated datasets
    all_texts.extend(load_or_cache("agentic_coding", load_ethanker_agentic))
    all_texts.extend(load_or_cache("mbpp", load_mbpp))
    all_texts.extend(load_or_cache("humaneval", load_humaneval))
    all_texts.extend(
        load_or_cache("code_search_net_multilang_noannot", load_code_search_net)
    )
    all_texts.extend(
        load_or_cache(
            f"difficulty_seed_code_{MAX_CHAR_LENGTH}", load_difficulty_seed_code
        )
    )

    logger.info(f"Total raw texts: {len(all_texts):,}")

    # Clean
    all_texts = [clean_text(t) for t in all_texts]

    # Filter (ASCII ratio, length bounds)
    all_texts = [t for t in all_texts if is_valid_text(t)]
    logger.info(f"After validation filtering: {len(all_texts):,}")

    # Deduplicate
    all_texts = deduplicate(all_texts)
    logger.info(f"After deduplication: {len(all_texts):,}")

    # Shuffle BEFORE capping. Sources are appended in fixed order, so slicing an
    # ordered list drops whole tail sources: a previous run capped 2,227,462 ->
    # 2,000,000 and silently discarded 227,462 prompts, every one of them from
    # difficulty_seed_code (the last source appended, and the one with the
    # longest problem statements). Shuffling first makes the cap a uniform
    # sample across sources instead.
    random.shuffle(all_texts)

    # Cap total prompts
    if len(all_texts) > MAX_PROMPTS:
        dropped = len(all_texts) - MAX_PROMPTS
        all_texts = all_texts[:MAX_PROMPTS]
        logger.info(
            f"Capped to {MAX_PROMPTS:,} prompts "
            f"({dropped:,} dropped uniformly at random across sources)"
        )

    # Length distribution summary
    log_dataset_summary(all_texts, "Final dataset")

    # Show samples regardless of mode
    logger.info("Sample prompts:")
    for i in range(min(10, len(all_texts))):
        preview = all_texts[i][:120].replace("\n", " ")
        logger.info(f"  [{i + 1}] {preview}...")

    if dry_run:
        logger.info("=" * 60)
        logger.info("DRY RUN complete — no files written.")
        logger.info("=" * 60)
        return

    # Split 90/10
    val_size = int(len(all_texts) * VAL_RATIO)
    val_texts = all_texts[:val_size]
    train_texts = all_texts[val_size:]

    logger.info(f"Train: {len(train_texts):,}, Val: {len(val_texts):,}")

    # Write output
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_path = OUTPUT_DIR / "train.jsonl"
    val_path = OUTPUT_DIR / "val.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for text in train_texts:
            f.write(json.dumps({"text": text}) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for text in val_texts:
            f.write(json.dumps({"text": text}) + "\n")

    # Stats
    train_chars = sum(len(t) for t in train_texts)
    val_chars = sum(len(t) for t in val_texts)
    avg_len = train_chars / len(train_texts) if train_texts else 0

    logger.info(f"Train: {len(train_texts):,} prompts, {train_chars:,} chars")
    logger.info(f"Val:   {len(val_texts):,} prompts, {val_chars:,} chars")
    logger.info(f"Avg prompt length: {avg_len:.0f} chars")

    logger.info("Download complete!")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and prepare quality-filtered autocomplete training data."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute filter stats and show samples without writing output files.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(dry_run=args.dry_run)
