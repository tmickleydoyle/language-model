#!/usr/bin/env python3
"""Collect what a code model is trained on: files, and commits that changed them.

Two sources, used together or alone:

- Commits from a Hugging Face dataset in the CommitPack format. Each row is one
  file before and after a commit, with the commit message. bigcode/commitpackft
  is small (5,868 TypeScript commits) and permissively licensed;
  bigcode/commitpack has about a million TypeScript commits.
- Repositories on disk (--local-dir): the source files of every repository in a
  directory, kept together so the model sees how an application is laid out.

Writes {train,val}.jsonl, one JSON object per line. A file is
{"repo", "path", "text"}; a commit also has "old", the file before it, and
"message". A repository of the dataset is in train or in val, never in both.
Files read from disk are split one by one: a handful of repositories would
leave val empty.

Text that is tiny, huge or minified is left out, and so is an exact copy of
something already written. A dataset of commits holds many versions of the
same file; every version after the first is marked "repeat", and is then used
for the change it made but not once more as a file.

Usage:
  python scripts/download_code_data.py
  python scripts/download_code_data.py --dataset bigcode/commitpack --rows 200000
  python scripts/download_code_data.py --rows 0 --local-dir ~/code

Output: data/code/{train,val}.jsonl
"""

import argparse
import hashlib
import itertools
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.paths import CODE_DATA

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

VAL_PERCENT = 10
MIN_CHARS = 50
MAX_CHARS = 200_000
# Longer lines than this are minified or generated code
MAX_LINE_CHARS = 1000
LOG_EVERY_RECORDS = 50_000

SOURCE_EXTENSIONS = ".ts,.tsx,.js,.jsx,.json,.css,.html,.md"
SKIPPED_DIRECTORIES = {
    "node_modules",
    "dist",
    "build",
    "out",
    "coverage",
    "vendor",
    "target",
}
SKIPPED_FILES = {"package-lock.json", "npm-shrinkwrap.json"}


def is_source(text: str) -> bool:
    """Whether text looks like code somebody wrote, by its size and line lengths."""
    if not MIN_CHARS <= len(text) <= MAX_CHARS:
        return False
    return max(len(line) for line in text.splitlines()) <= MAX_LINE_CHARS


def clean(
    records: Iterable[Dict[str, Any]], seen: Optional[Set[bytes]] = None
) -> Iterator[Dict[str, Any]]:
    """Drop what is not source or is an exact copy; mark later versions of a file.

    ``seen`` remembers what was kept; pass the same set to compare several
    sources with each other.
    """
    seen = set() if seen is None else seen
    for record in records:
        old: Optional[str] = record.get("old")
        if not is_source(record["text"]) or (old is not None and not is_source(old)):
            continue
        content = _digest(record["text"], old or "")
        if content in seen:
            continue
        seen.add(content)

        file = _digest("file", record["repo"], record["path"])
        if file in seen:
            record["repeat"] = True
        seen.add(file)
        yield record


def _digest(*parts: str) -> bytes:
    return hashlib.sha256("\0".join(parts).encode("utf-8")).digest()


def split_of(name: str) -> str:
    """The split a repository or file belongs to, the same on every run."""
    bucket = int(hashlib.sha256(name.encode("utf-8")).hexdigest(), 16) % 100
    return "val" if bucket < VAL_PERCENT else "train"


def commit_records(
    dataset: str, language: str, rows: int, licenses: tuple = ()
) -> Iterator[Dict[str, Any]]:
    """Stream commits of one language from a dataset in the CommitPack format.

    With ``licenses``, only commits to repositories under one of them are kept.
    """
    from huggingface_hub import HfFileSystem

    hub = HfFileSystem()
    files = sorted(hub.glob(f"datasets/{dataset}/data/{language}/*.jsonl"))
    if not files:
        raise FileNotFoundError(f"{dataset} has no data/{language}/*.jsonl")

    def lines() -> Iterator[str]:
        for file in files:
            with hub.open(file, "r", encoding="utf-8") as stream:
                yield from stream

    for row in map(json.loads, itertools.islice(lines(), rows)):
        if licenses and row["license"] not in licenses:
            continue
        record = {
            "repo": row["repos"].split(",")[0],
            "path": row["new_file"],
            "text": row["new_contents"],
        }
        if row["old_contents"] and row["old_contents"] != row["new_contents"]:
            record["old"] = row["old_contents"]
            record["message"] = row["subject"]
        yield record


def local_records(directory: Path, extensions: tuple) -> Iterator[Dict[str, Any]]:
    """The source files of every repository in ``directory``, a repository at a time.

    A repository is a subdirectory, or ``directory`` itself if it is one.
    """
    is_repository = (directory / ".git").exists() or (
        directory / "package.json"
    ).exists()
    repositories = (
        [directory]
        if is_repository
        else sorted(path for path in directory.iterdir() if path.is_dir())
    )
    for repository in repositories:
        for folder, folders, names in os.walk(repository):
            # Sorted for the same order on every machine; pruned so that
            # node_modules is never entered.
            folders[:] = sorted(
                name
                for name in folders
                if name not in SKIPPED_DIRECTORIES and not name.startswith(".")
            )
            for name in sorted(names):
                path = Path(folder) / name
                if path.suffix not in extensions or name in SKIPPED_FILES:
                    continue
                try:
                    text = path.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                yield {
                    "repo": repository.name,
                    "path": path.relative_to(repository).as_posix(),
                    "text": text,
                }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect files and commits for a code model."
    )
    parser.add_argument(
        "--dataset",
        default="bigcode/commitpackft",
        help="Hugging Face dataset in the CommitPack format",
    )
    parser.add_argument(
        "--language",
        default="typescript",
        help="Language directories of the dataset to read, separated by commas",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=100_000,
        help="Commits to read per language at most (0: none, only --local-dir)",
    )
    parser.add_argument(
        "--licenses",
        default="",
        help="Keep only commits under these licenses, separated by commas, "
        "e.g. mit,apache-2.0,bsd-3-clause (default: all)",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        action="append",
        default=[],
        help="Directory of repositories on disk to read as well (repeatable)",
    )
    parser.add_argument(
        "--extensions",
        default=SOURCE_EXTENSIONS,
        help="File extensions read from --local-dir",
    )
    parser.add_argument("--output-dir", type=Path, default=CODE_DATA)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Each source with the name that decides the split of one of its records
    sources: List[Tuple[Iterator[Dict[str, Any]], Callable[[Dict[str, Any]], str]]] = []
    licenses = tuple(name.strip() for name in args.licenses.split(",") if name.strip())
    if args.rows > 0:
        for language in args.language.split(","):
            logger.info(f"Streaming {language} commits of {args.dataset}...")
            commits_of = commit_records(
                args.dataset, language.strip(), args.rows, licenses
            )
            sources.append((commits_of, lambda record: record["repo"]))
    for directory in args.local_dir:
        directory = directory.expanduser()
        if not directory.is_dir():
            logger.error(f"{directory} is not a directory")
            sys.exit(1)
        logger.info(f"Reading repositories in {directory}...")
        files = local_records(directory, tuple(args.extensions.split(",")))
        sources.append((files, lambda record: f"{record['repo']}/{record['path']}"))
    if not sources:
        logger.error("Nothing to read: --rows is 0 and there is no --local-dir.")
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "val": 0}
    commits = 0
    seen: Set[bytes] = set()
    outputs = {
        split: open(args.output_dir / f"{split}.jsonl", "w", encoding="utf-8")
        for split in counts
    }
    try:
        for records, split_name in sources:
            for record in clean(records, seen):
                split = split_of(split_name(record))
                outputs[split].write(json.dumps(record) + "\n")
                counts[split] += 1
                commits += "old" in record
                if sum(counts.values()) % LOG_EVERY_RECORDS == 0:
                    logger.info(f"  {sum(counts.values()):,} records")
    finally:
        for output in outputs.values():
            output.close()

    if not counts["train"] or not counts["val"]:
        logger.error(f"Too little data for two splits: {counts}")
        sys.exit(1)
    logger.info(
        f"train: {counts['train']:,} records, val: {counts['val']:,} records "
        f"({commits:,} of them commits)"
    )
    logger.info(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
