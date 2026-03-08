#!/usr/bin/env python3
"""Download and prepare quality-filtered coding prompts for autocomplete training.

Sources:
1. Modotte/CodeX-7M-Non-Thinking — 7.36M coding prompts (input column only)
2. nvidia/OpenCodeInstruct — quality-filtered instructions
3. Supplemental curated datasets (MBPP, HumanEval, CodeSearchNet, etc.)

Quality filters applied to OpenCodeInstruct:
- tests_execution_status contains "pass"
- average_test_score in top percentile (configurable cutoff)
- Instruction length 30-1200 chars
- Code (output) length 50-3000 chars
- ASCII ratio >= 0.85
- MD5 deduplication

Expected output: ~6-7M high-quality prompts after filtering and deduplication.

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

# Text validation thresholds
MIN_LENGTH = 10
MAX_CHAR_LENGTH = 1500
MIN_ASCII_RATIO = 0.85

# Quality filter thresholds for OpenCodeInstruct
MIN_INSTRUCTION_LENGTH = 30
MAX_INSTRUCTION_LENGTH = 1200
MIN_CODE_LENGTH = 50
MAX_CODE_LENGTH = 3000
TEST_SCORE_PERCENTILE = 0.50  # Keep top 50% (scores above 50th percentile)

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
    """Filter out invalid or non-English texts."""
    if len(text) < MIN_LENGTH:
        return False
    if len(text) > MAX_CHAR_LENGTH:
        return False
    ascii_count = sum(1 for c in text if ord(c) < 128)
    if ascii_count / len(text) < MIN_ASCII_RATIO:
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
# OpenCodeInstruct — quality-filtered loading
# ---------------------------------------------------------------------------


def compute_score_cutoff(ds, percentile: float) -> float:
    """Sample the dataset to determine the test-score cutoff for the given percentile."""
    sample_size = min(100_000, len(ds))
    indices = random.sample(range(len(ds)), sample_size)
    scores = []
    for idx in indices:
        row = ds[idx]
        score = row.get("average_test_score")
        if score is not None:
            try:
                scores.append(float(score))
            except (ValueError, TypeError):
                continue

    if not scores:
        logger.warning("No valid test scores found; using cutoff 0.0")
        return 0.0

    scores.sort()
    cutoff_idx = int(len(scores) * percentile)
    cutoff = scores[min(cutoff_idx, len(scores) - 1)]

    logger.info(
        f"Score distribution (n={len(scores):,}): "
        f"min={scores[0]:.3f}, median={scores[len(scores) // 2]:.3f}, "
        f"max={scores[-1]:.3f}, p{int(percentile * 100)} cutoff={cutoff:.3f}"
    )
    return cutoff


def load_opencode_instruct() -> list[str]:
    """Load OpenCodeInstruct with quality filters on metadata fields."""
    logger.info("Loading nvidia/OpenCodeInstruct with quality filtering...")
    try:
        ds = load_dataset("nvidia/OpenCodeInstruct", split="train")
    except Exception as e:
        logger.warning(f"Failed to load OpenCodeInstruct: {e}")
        return []

    logger.info(f"  Raw dataset size: {len(ds):,}")

    # Determine test-score cutoff from distribution
    score_cutoff = compute_score_cutoff(ds, TEST_SCORE_PERCENTILE)

    accepted: list[str] = []
    skipped_status = 0
    skipped_score = 0
    skipped_instr_len = 0
    skipped_code_len = 0

    for i, row in enumerate(ds):
        # 1. Test execution status must contain "pass"
        status = row.get("tests_execution_status", "")
        if not isinstance(status, str) or "pass" not in status.lower():
            skipped_status += 1
            continue

        # 2. Average test score above cutoff
        score = row.get("average_test_score")
        try:
            score_val = float(score) if score is not None else 0.0
        except (ValueError, TypeError):
            score_val = 0.0
        if score_val < score_cutoff:
            skipped_score += 1
            continue

        # 3. Instruction length in range
        instruction = row.get("input", "")
        if not isinstance(instruction, str):
            continue
        instruction = instruction.strip()
        if len(instruction) < MIN_INSTRUCTION_LENGTH:
            skipped_instr_len += 1
            continue
        if len(instruction) > MAX_INSTRUCTION_LENGTH:
            skipped_instr_len += 1
            continue

        # 4. Code (output) length in range
        code = row.get("output", "")
        if not isinstance(code, str):
            code = ""
        if len(code) < MIN_CODE_LENGTH or len(code) > MAX_CODE_LENGTH:
            skipped_code_len += 1
            continue

        accepted.append(instruction)

        if (i + 1) % 500_000 == 0:
            logger.info(
                f"  Processed {i + 1:,} rows, accepted {len(accepted):,} so far..."
            )

    logger.info(
        f"  OpenCodeInstruct filtering results:\n"
        f"    Accepted: {len(accepted):,}\n"
        f"    Skipped (test status): {skipped_status:,}\n"
        f"    Skipped (test score < {score_cutoff:.3f}): {skipped_score:,}\n"
        f"    Skipped (instruction length): {skipped_instr_len:,}\n"
        f"    Skipped (code length): {skipped_code_len:,}"
    )
    return accepted


# ---------------------------------------------------------------------------
# Supplemental curated datasets
# ---------------------------------------------------------------------------


def load_codex_7m() -> list[str]:
    """Load Modotte/CodeX-7M-Non-Thinking input column (coding prompts)."""
    logger.info("Loading Modotte/CodeX-7M-Non-Thinking (input column, streaming)...")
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

        if (i + 1) % 1_000_000 == 0:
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


def load_code_search_net() -> list[str]:
    """Load CodeSearchNet function docstrings (Python subset)."""
    logger.info("Loading code_search_net (python)...")
    try:
        ds = load_dataset("code_search_net", "python", split="train")
    except Exception as e:
        logger.warning(f"Failed to load CodeSearchNet: {e}")
        return []

    texts = []
    for row in ds:
        value = row.get("func_documentation_string", "")
        if isinstance(value, str) and len(value.strip()) > MIN_LENGTH:
            texts.append(value.strip())

    logger.info(f"  Extracted {len(texts):,} texts from CodeSearchNet")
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

    # Primary: CodeX-7M coding prompts (largest source)
    all_texts.extend(load_or_cache("codex_7m", load_codex_7m))

    # Secondary: quality-filtered OpenCodeInstruct
    all_texts.extend(load_or_cache("opencode_instruct", load_opencode_instruct))

    # Supplemental curated datasets
    all_texts.extend(load_or_cache("agentic_coding", load_ethanker_agentic))
    all_texts.extend(load_or_cache("mbpp", load_mbpp))
    all_texts.extend(load_or_cache("humaneval", load_humaneval))
    all_texts.extend(load_or_cache("code_search_net", load_code_search_net))
    all_texts.extend(load_or_cache("difficulty_seed_code", load_difficulty_seed_code))

    logger.info(f"Total raw texts: {len(all_texts):,}")

    # Clean
    all_texts = [clean_text(t) for t in all_texts]

    # Filter (ASCII ratio, length bounds)
    all_texts = [t for t in all_texts if is_valid_text(t)]
    logger.info(f"After validation filtering: {len(all_texts):,}")

    # Deduplicate
    all_texts = deduplicate(all_texts)
    logger.info(f"After deduplication: {len(all_texts):,}")

    # Length distribution summary
    log_dataset_summary(all_texts, "Final dataset")

    # Show samples regardless of mode
    logger.info("Sample prompts:")
    random.shuffle(all_texts)
    for i in range(min(10, len(all_texts))):
        preview = all_texts[i][:120].replace("\n", " ")
        logger.info(f"  [{i + 1}] {preview}...")

    if dry_run:
        logger.info("=" * 60)
        logger.info("DRY RUN complete — no files written.")
        logger.info(
            f"To tune: adjust TEST_SCORE_PERCENTILE (currently {TEST_SCORE_PERCENTILE})"
        )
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
