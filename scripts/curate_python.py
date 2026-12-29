#!/usr/bin/env python3
"""Combine checked business scripts with collection-oriented Python examples."""

import argparse
import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.tokenizer_hf import HFTokenizer
from scripts.download_python_data import sha256
from scripts.prepare_expansion import Screen, instruction_key, pack, shape

COLLECTION = re.compile(
    r"(?i)\b(?:lists?|tables?|dictionaries|dictionary|arrays?|records?|datasets?|time series|sequences?|mapping|set of|collections?|data points|tuples?|matri(?:x|ces)|rows?)\b"
)


def collection_task(prompt, tree):
    if not COLLECTION.search(prompt):
        return False
    return any(
        isinstance(n, (ast.For, ast.comprehension, ast.Subscript))
        or (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id
            in ("min", "max", "len", "sum", "mean", "sorted", "median", "Counter")
        )
        for n in ast.walk(tree)
    )


def task_key(prompt):
    """Ignore the sample I/O, example values and backtick-quoted identifiers."""
    text = re.split(
        r"(?im)^[ #*]*(?:example|sample|input:|output:)", prompt, maxsplit=1
    )[0]
    text = re.sub(r"`[A-Za-z_]+`|\b[0-9]+(?:\.[0-9]+)?\b", "_", text or prompt)
    return instruction_key(text)


def family(tree):
    name = next(n.name for n in tree.body if isinstance(n, ast.FunctionDef))
    return re.sub(r"_?(?:v)?[0-9]+$", "", name.casefold())


def curated_rows(python, business, counts):
    families = Counter()
    training_names = set()
    prompts = set()
    # Never promote a validation example. Exclude validation functions from
    # families already seen in training, even with different syntax.
    for split in ("train", "validation"):
        for folder, topic in (
            (business, "business"),
            (python, "analytics"),
            (python, "python"),
        ):
            path = folder / topic / f"{split}.jsonl"
            with path.open(encoding="utf-8") as f:
                for row in map(json.loads, f):
                    counts["read"] += 1
                    tree = ast.parse(row["code"])
                    group = row["group"]
                    if shape(ast.parse(row["code"])) != group or (
                        int(group[:8], 16) % 20 == 0
                    ) != (split == "validation"):
                        raise ValueError(
                            f"Invalid group or split in {path}: {row['id']}"
                        )
                    if topic == "business":
                        row["origin"] = "gretel"
                        row["topic"] = "analytics"
                        yield row
                        continue
                    name = family(tree)
                    if topic == "analytics" and not collection_task(
                        row["prompt"], tree
                    ):
                        counts["not_collection"] += 1
                        continue
                    if split == "validation" and name in training_names:
                        counts["function_in_train"] += 1
                        continue
                    key = task_key(row["prompt"])
                    if key in prompts or families[name] >= 10:
                        counts["repeated_task"] += 1
                        continue
                    if split == "train":
                        training_names.add(name)
                    prompts.add(key)
                    families[name] += 1
                    row["origin"] = "nvidia"
                    row["family"] = name
                    yield row


def manifest(folder, tok, topics):
    info = json.loads((folder / "source.json").read_text(encoding="utf-8"))
    if info["tokenizer"] != tok.fingerprint:
        raise ValueError("Unexpected tokenizer")
    for topic in topics:
        for split in ["train", "validation"]:
            path = f"{topic}/{split}.jsonl"
            if sha256(folder / path) != info["hashes"][path]:
                raise ValueError(f"Changed data: {path}")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python-dir", type=Path, required=True)
    parser.add_argument("--business-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    tok = HFTokenizer(str(args.tokenizer))
    sources = {
        "nvidia": manifest(args.python_dir, tok, ["analytics", "python"]),
        "gretel": manifest(args.business_dir, tok, ["business"]),
    }
    screen = Screen()
    screen.excluded = sources["nvidia"]["excluded"]
    if screen.excluded != sources["gretel"]["excluded"]:
        parser.error("Both input builds must reserve the same prior splits and quizzes")
    counts = Counter()
    rows = curated_rows(args.python_dir, args.business_dir, counts)
    pack(
        args.output_dir,
        tok,
        rows,
        screen,
        counts,
        ("analytics", "python"),
        dict(sources=sources),
        shape_limit=100,
    )


if __name__ == "__main__":
    main()
