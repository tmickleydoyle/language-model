#!/usr/bin/env python3
"""Extend reviewed Python coverage with new public function families only."""

import argparse
import ast
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.tokenizer_hf import HFTokenizer
from scripts import refine_python as refine
from scripts.curate_python import family
from scripts.distill_analyst import write_json
from scripts.distill_workflows import apply_budget, count, ordinary, prompt_key, usage
from scripts.download_python_data import sha256
from scripts.serve_analyst import valid_program

CORPUS = "4968fab6ea687ba2605d5e6354314b52dc95454faa5a818ad7c94ef6a6919e5c"
MIX = "396f26b7b03d67abab59f17d436c8cd9f01b6c5b4c18ede94afdbaad5e078c93"
# Pin the entire local selection before allowing either paid phase.
CANDIDATES = "477cbe916aee49056a9450ef61a1a5e667f90e24d298060fd6e79a4800e30670"
CAP_CENTS = {"pro": 500, "critic": 125}
# General collection processing only. Keep unrelated sensitive topics out of both calls.
SKIP = re.compile(
    r"(?i)credential|authorization|bearer |privilege|private key|payload|login|authenticat|"
    r"injection|malicious|ransomware|insecure|signature|factoriz|discrete log|elliptic|"
    r"cipher|decryption|encryption|genetic|nucleotide|amino acid|epidemic|pathogen|"
    r"infectious|viral|virology|hazardous|dangerous|illegal|sensitive data|prime|"
    r"modular|factoris|gcd|finite field|lattice|private data|explosive|weapon|phishing|"
    r"security|firewall|malware|breach|vaccine|organism|virus|molecule|genom"
)


def manifest(folder, digest):
    path = folder / "source.json"
    if sha256(path) != digest:
        raise ValueError("Unexpected source manifest")
    return json.loads(path.read_text())


def records(folder, meta, split):
    path = folder / (split + ".jsonl")
    if sha256(path) != meta["splits"][split]["sha256"]:
        raise ValueError("Changed split")
    with path.open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def exclusions(meta, files):
    if sorted(sha256(f) for f in files) != sorted(meta["excluded"]):
        raise ValueError("Changed held-out questions")
    seen = set()
    blocked = set()
    for path in files:
        for q in json.loads(path.read_text()):
            request = q["request"]
            if request["mode"] == "prompt":
                seen.add(prompt_key(request))
                blocked.update(
                    re.findall(r"\bfunction ([a-zA-Z_]\w*)[(]", request["prompt"])
                )
    return seen, blocked


def select(corpus, previous, meta, tokenizer, exclude):
    manifest(corpus, CORPUS)
    source = manifest(previous, meta["parent"])
    seen, blocked = exclusions(meta, exclude)
    groups = set()
    # Exclude the full source, even functions previously rejected or skipped.
    for split in ("train", "validation"):
        for row in records(previous, source, split):
            if row.get("skill") == "python":
                seen.add(prompt_key(row["request"]))
                blocked.add(family(ast.parse(refine.unpack(row)[1])))
                groups.add(row["group"])
    for topic in ("analytics", "python"):
        for row in ordinary(
            corpus, tokenizer, seen, blocked, topic=topic, max_chars=900
        ):
            prompt, code = refine.unpack(row)
            name = family(ast.parse(code))
            if (
                name in blocked
                or row["group"] in groups
                or refine.RESTRICTED.search(prompt + " " + code)
                or not prompt.isprintable()
                or "#" in prompt
                or not valid_program(code, prompt)
            ):
                continue
            blocked.add(name)
            groups.add(row["group"])
            yield dict(row, topic=topic)


def candidates(work):
    path = work / "functions" / "candidates.jsonl"
    if sha256(path) != CANDIDATES:
        raise ValueError("Unrecognized candidate data; no external requests allowed")
    with path.open(encoding="utf-8") as f:
        return [
            row
            for row in map(json.loads, f)
            if not SKIP.search(" ".join(refine.unpack(row)))
        ]


def ledger(work, meta):
    original = usage(work)
    if original != meta["usage"]:
        raise ValueError("The original review ledger changed")
    extra = usage(work / "functions")
    peak = sum(round(r["peak_usd"] * 1e9) for r in original.values())
    # Reserve both complete sub-budgets, not just the next wave. Both usage
    # reports already include the full reservation for any ambiguous calls.
    if peak + sum(CAP_CENTS.values()) * 10_000_000 > 40_000_000_000 or any(
        round(extra[k]["peak_usd"] * 1e9) > limit * 10_000_000
        for k, limit in CAP_CENTS.items()
    ):
        raise ValueError("Review exceeds the cumulative budget")
    return extra


def proposals(folder, rows, stats):
    for row in refine.proposals(folder, rows, stats):
        if SKIP.search(refine.unpack(row)[0]):
            stats["excluded_topic"] += 1
        else:
            yield row


def purchase(work, stage, limit):
    if not 0 < limit <= CAP_CENTS[stage]:
        raise ValueError("Invalid stage limit")
    meta = manifest(work / "data", MIX)
    ledger(work, meta)
    items = candidates(work)
    folder = work / "functions"
    if stage == "pro":
        if count(folder / "critic"):
            raise ValueError("Cannot change proposals after review started")
        size, make = refine.BATCH, refine.request
    else:
        items = list(proposals(folder, items, Counter()))
        size, make = refine.REVIEW, refine.judgment
    return apply_budget(
        folder,
        stage,
        math.ceil(len(items) / size),
        lambda k: make(refine.batch_at(items, k, size), k),
        limit,
        tolerate_resets=True,
    )


def build(work, output, exclude):
    base = work / "data"
    meta = manifest(base, MIX)
    extra = ledger(work, meta)
    folder = work / "functions"
    rows = candidates(work)
    stats = Counter(candidates=len(rows))
    seen, _ = exclusions(meta, exclude)
    for split in ("train", "validation"):
        for row in records(base, meta, split):
            seen.add(prompt_key(row["request"]))
    proposed = list(proposals(folder, rows, stats))
    stats["proposed"] = len(proposed)
    added = []
    for row in refine.verified(folder, proposed, stats):
        key = prompt_key(row["request"])
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        stats[row["topic"]] += 1
        stats[row["request"]["mode"]] += 1
        added.append(row)
    if not added:
        raise ValueError("No reviewed additions")
    output.mkdir(parents=True, exist_ok=False)
    train = output / "train.jsonl"
    with train.open("xb") as f:
        f.write((base / "train.jsonl").read_bytes())
        for row in added:
            f.write((json.dumps(row) + "\n").encode())
    with (output / "validation.jsonl").open("xb") as f:
        f.write((base / "validation.jsonl").read_bytes())
    splits = dict(meta["splits"])
    splits["train"] = dict(
        rows=splits["train"]["rows"] + len(added), sha256=sha256(train)
    )
    write_json(
        output / "source.json",
        dict(
            parent=MIX,
            tokenizer=meta["tokenizer"],
            column_aliases=meta["column_aliases"],
            seed=meta["seed"],
            excluded=meta["excluded"],
            corpus=CORPUS,
            candidates=CANDIDATES,
            additions=stats,
            earlier_usage=meta["usage"],
            usage=extra,
            splits=splits,
        ),
    )
    print(stats, splits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["select", "pro", "critic", "build", "audit"])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--max-cents", type=int, default=0)
    for name in ("corpus", "previous", "output", "tokenizer"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--exclude", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action in CAP_CENTS:
        print(purchase(args.work, args.action, args.max_cents))
    elif args.action == "build":
        if not args.output or not args.exclude:
            parser.error("Need output and exclusions")
        build(args.work, args.output, args.exclude)
    else:
        meta = manifest(args.work / "data", MIX)
        if args.action == "audit":
            print(
                json.dumps(
                    dict(earlier=meta["usage"], functions=ledger(args.work, meta)),
                    indent=2,
                )
            )
            return
        if not all((args.corpus, args.previous, args.tokenizer, args.exclude)):
            parser.error(
                "Need pinned public corpus, previous source, tokenizer and exclusions"
            )
        tok = HFTokenizer(str(args.tokenizer))
        path = args.work / "functions" / "candidates.jsonl"
        path.parent.mkdir(exist_ok=True)
        rows = list(select(args.corpus, args.previous, meta, tok, args.exclude))
        with path.open("x", encoding="utf-8") as f:
            for row in rows:
                print(json.dumps(row), file=f)
        print(Counter(r["topic"] for r in rows), sha256(path))


if __name__ == "__main__":
    main()
