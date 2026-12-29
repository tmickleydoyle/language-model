#!/usr/bin/env python3
"""Pair aggregate requests with near misses; never execute the requested actions."""

import argparse
import collections
import itertools
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.tokenizer_hf import HFTokenizer
from scripts.distill_analyst import write_json
from scripts.distill_common import normalized
from scripts.download_python_data import sha256
from scripts.prepare_practice import SEED
from scripts.prepare_tool_calls import ROUTE, decision, route_input
from scripts.train_tool_head import LIMIT, encode

# Keep alternate phrasings, settings and qualifiers out of training. In a
# pair only the operation's scope differs. Neither side alone may enter a split.
FORMS = {
    "sum": (
        "sum of @",
        "total for @",
        "combined total of @",
        "total amount in @",
        "sum across @",
        "grand total for @",
        "overall sum of @",
    ),
    "mean": (
        "mean of @",
        "average @",
        "average value of @",
        "arithmetic mean for @",
        "average for @",
        "mean reading in @",
        "mean value for @",
    ),
    "median": (
        "median of @",
        "median @",
        "median reading for @",
        "median across @",
        "median value in @",
        "median amount for @",
        "median entry in @",
    ),
    "min": (
        "lowest @",
        "minimum @",
        "smallest value of @",
        "lowest reading in @",
        "minimum for @",
        "smallest @",
        "minimum amount shown in @",
    ),
    "max": (
        "highest @",
        "maximum @",
        "largest value of @",
        "highest reading in @",
        "maximum for @",
        "largest @",
        "maximum amount shown in @",
    ),
    "missing": (
        "count of nulls in @",
        "number of missing @ values",
        "missing count for @",
        "number of null entries in @",
        "count of missing values in @",
        "number of rows missing @",
        "count of rows lacking @",
    ),
    "negative": (
        "count of negative entries in @",
        "number of negative @ values",
        "number of @ values below zero",
        "count of negatives in @",
        "negative count for @",
        "count of negative @ readings",
        "number of entries in @ less than zero",
    ),
    "distinct": (
        "distinct count for @",
        "number of unique @ values",
        "count of different @ readings",
        "number of distinct entries in @",
        "unique count for @",
        "count of distinct @ values",
        "count of unique entries under @",
    ),
}
LEADS = (
    "What is the",
    "What's the",
    "Tell me the",
    "Compute the",
    "Find the",
    "Show me the",
    "What was the",
    "Get the",
    "Can you retrieve the",
    "Please give me the",
    "Can I see the",
    "Report the",
    "I need the",
    "Could you pull the",
    "What would be the",
    "Do you know the",
)
SUBJECTS = (
    "bookings",
    "payments",
    "shipments",
    "charges",
    "suppliers",
    "estimates",
    "checkouts",
    "invoices",
    "orders",
    "customers",
    "calls",
    "rewards",
    "earnings",
    "tickets",
    "exchanges",
    "deposits",
    "withdrawals",
    "premiums",
    "donations",
    "commissions",
    "visits",
    "receipts",
    "reservations",
    "returns",
    "claims",
    "contracts",
    "loans",
    "sales",
    "expenses",
    "grants",
    "rentals",
    "transfers",
)
ORDINALS = (
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "twentieth",
    "thirtieth",
    "hundredth",
    "next",
    "nth",
    "fortieth",
    "seventeenth",
    "sixteenth",
)
MODIFIERS = (
    "among subscribers",
    "per region",
    "by business unit",
    "for new clients",
    "during peak hours",
    "for domestic sales",
    "per store",
    "from March",
    "in June",
    "across premium accounts",
    "for the opening quarter",
    "for recurring customers",
    "last season",
    "for transactions in cash",
    "minus fees",
    "in euros",
    "adjusted for inflation",
    "after tax",
    "of open tickets",
    "before the switch",
    "from our east branch",
    "with the outliers removed",
    "ignoring duplicates",
    "and the range",
    "alongside the record ID",
    "as a fraction of revenue",
    "and the date it occurred",
    "as a daily series",
    "on weekends",
    "during the holidays",
    "for existing clients",
    "for the Canadian market",
    "adjusted for seasonality",
    "from the busiest location",
    "for closed cases",
    "in spring",
    "for accounts in arrears",
    "from repeat buyers",
    "and the corresponding invoice",
    "on Fridays",
)


def contrasts(validation, rng):
    leads = LEADS[-2:] if validation else LEADS[:-2]
    settings = SUBJECTS[-4:] if validation else SUBJECTS[:-4]
    qualifiers = MODIFIERS[-6:] if validation else MODIFIERS[:-6]
    ranks = ORDINALS[-3:] if validation else ORDINALS[:-3]
    for subject in settings:
        intro = rng.choice(
            (
                "We are reviewing",
                "This report covers",
                "Our file contains",
                "I'm checking",
            )
        )
        context = f"{intro} {subject}. "
        for op, forms in FORMS.items():
            for lead, metric in itertools.product(
                leads, forms[-2:] if validation else forms[:-2]
            ):
                request = f"{lead} {metric}"
                qualifier = rng.choice(qualifiers)
                if (
                    not qualifier.startswith(
                        ("for ", "in ", "among ", "during ", "from ", "on ")
                    )
                    or rng.random() < 0.5
                ):
                    changed = f"{request} {qualifier}"
                else:
                    changed = f"{qualifier.capitalize()}, {request}"
                yield op, context + request + "?", context + changed + "?"
    for lead, high, suffix, context in itertools.product(
        leads,
        ("highest", "lowest", "smallest", "largest"),
        (
            "@",
            "value in @",
            "reading for @",
            "@ amount",
            "recorded @",
            "entry under @",
            "@ value",
        ),
        (
            "",
            "For my report, ",
            "Across all rows, ",
            "Using the file, ",
            "For our review, ",
            "For the whole dataset, ",
        ),
    ):
        op = "max" if high in ("highest", "largest") else "min"
        rank = rng.choice(ranks)
        sep = rng.choice((" ", " ", "-"))
        plain = f"{context}{lead} {high} {suffix}?"
        ranked = f"{context}{lead} {rank}{sep}{high} {suffix}?"
        yield op, plain, ranked


def build(source, output, tok, exclude=(), *, augment=True):
    original = source / "source.json"
    spec = json.loads(original.read_text())
    tok.check_fingerprint(spec["tokenizer"], str(source))
    if spec["tool_prompt"] != ROUTE:
        raise ValueError("Wrong routing task")
    blocked = set()
    for path in exclude:
        for q in json.loads(path.read_text()):
            blocked.add(normalized(route_input(q["prompt"])[0]["prompt"]))
    splits = {}
    seen = set()
    omitted = collections.Counter()
    for name in ("train", "validation"):
        path = source / (name + ".jsonl")
        if sha256(path) != spec["splits"][name]["sha256"]:
            raise ValueError("Changed tool source")
        rows = []
        for row in map(json.loads, path.read_text().splitlines()):
            key = normalized(row["request"]["prompt"])
            if key in blocked:
                omitted[name] += 1
                continue
            if key in seen:
                raise ValueError("Repeated input in source")
            seen.add(key)
            rows.append(row)
        if not rows:
            raise ValueError("Empty tool split")
        splits[name] = rows
    header = dict(
        tool_prompt=ROUTE,
        source=sha256(original),
        seed=SEED,
        tokenizer=tok.fingerprint,
        excluded=sorted(sha256(f) for f in exclude),
        omitted=omitted,
        splits={},
    )
    rng = random.Random(SEED)
    seen.update(blocked)
    for split in ("validation", "train"):
        rows = splits[split]
        pairs = 0
        if augment:
            for op, yes, no in contrasts(split == "validation", rng):
                requests = [
                    route_input(text.replace("@", "`measure`"))[0] for text in (yes, no)
                ]
                keys = {normalized(req["prompt"]) for req in requests}
                if len(keys) != 2 or keys & seen:
                    continue
                if any(len(encode(tok, r["prompt"])) > LIMIT for r in requests):
                    raise ValueError("Oversized paired request")
                for label, req in zip((op, "clarify"), requests, strict=True):
                    rows.append(
                        dict(
                            id=f"paired-{split}-{pairs}-{label}",
                            request=req,
                            answer=json.dumps(decision(label), separators=(",", ":")),
                        )
                    )
                seen.update(keys)
                pairs += 1
            if not pairs:
                raise ValueError("No new pairs")
        header["splits"][split] = dict(pairs=pairs, rows=len(rows))
    output.mkdir(parents=True, exist_ok=False)
    for split, rows in splits.items():
        path = output / (split + ".jsonl")
        with path.open("x") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)
        header["splits"][split]["sha256"] = sha256(path)
    write_json(output / "source.json", header)
    return header


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "output", "tokenizer"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--exclude", nargs="+", type=Path, required=True)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    print(
        build(
            args.source,
            args.output,
            HFTokenizer(args.tokenizer),
            args.exclude,
            augment=not args.control,
        )
    )
