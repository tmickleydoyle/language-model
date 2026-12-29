#!/usr/bin/env python3
"""One-turn, read-only Ollama function selection for a host-bound column."""

import argparse
import itertools
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.distill_analyst import write_json
from scripts.download_python_data import sha256
from scripts.prepare_practice import SEED

BOTH = "column_stats, describe_dataset"
DECLINE = "Please clarify."
# The caller binds a single quoted column. Never predict a data key or a value.
FIELD = chr(96) + "field1" + chr(96)
TERMS = {
    "sum": ("sum", "total", "total sum"),
    "mean": ("mean", "average", "arithmetic mean"),
    "median": ("median",),
    "min": ("min", "minimum", "lowest value", "smallest value"),
    "max": ("max", "maximum", "highest value", "largest value"),
}
COUNTS = {
    "negative": (
        "negative entries",
        "negative values",
        "negatives",
        "negative numbers",
    ),
    "missing": ("missing values", "nulls", "null entries", "missing entries"),
    "distinct": (
        "distinct values",
        "unique values",
        "different entries",
        "distinct entries",
    ),
}
ASK = (
    "Give me the",
    "What is the",
    "Find the",
    "Report the",
    "Compute the",
    "Show the",
    "Calculate the",
    "I need the",
    "What are the",
    "Please get the",
    "Return the",
    "What was the",
)
SCOPE = (
    "",
    " across all rows",
    " in the table",
    " over all records",
    " in the dataset",
    " for every row",
    " across the entire file",
    " across all entries",
    " in the full dataset",
)


def normalize(text):
    return " ".join(re.sub(r"`[^`]+`", FIELD, text).casefold().strip(" .?!").split())


def response(action):
    if not action:
        return DECLINE
    if action == "schema":
        call = dict(name="describe_dataset", arguments={})
    else:
        call = dict(name="column_stats", arguments=dict(operations=list(action)))
    return json.dumps(call, separators=(",", ":"))


def samples(rng, n, exclude):
    pick = rng.choice
    seen = set()
    rows = []

    def add(kind, count, generate, action, tools):
        for _ in range(200 * count):
            text = generate()
            normalized = normalize(text)
            available = pick(tools)
            prompt = "Tools: " + available + "\n" + text
            if normalized in exclude or prompt in seen:
                continue
            seen.add(prompt)
            rows.append(
                dict(
                    kind=kind,
                    request=dict(mode="prompt", prompt=prompt),
                    answer=response(action),
                )
            )
            count -= 1
            if count == 0:
                return
        raise ValueError("Not enough distinct prompts for " + kind)

    def stat(ops):
        first = ops[0]
        end = pick(SCOPE) + pick((".", "?", ""))
        if first in COUNTS:
            noun = pick(COUNTS[first])
            if first == "distinct" and rng.random() < 0.23:
                return "How many " + noun + " are there in " + FIELD + end
            if first in ("negative", "missing") and rng.random() < 0.25:
                return (
                    "How many "
                    + pick(("rows", "values", "entries"))
                    + " in "
                    + FIELD
                    + " are "
                    + first
                    + end
                )
            return (
                pick(
                    (
                        "Count the",
                        "How many",
                        "Find the number of",
                        "What is the count of",
                        "Show the count of",
                    )
                )
                + " "
                + noun
                + " in "
                + FIELD
                + end
            )
        term = pick(TERMS[first])
        if len(ops) == 2:
            term += pick((" and ", " and ", " and the ")) + pick(TERMS[ops[1]])
        start = pick(ASK)
        if rng.random() < 0.15:
            return "For " + FIELD + ", " + start.lower() + " " + term + end
        return (
            start + " " + term + pick((" of ", " of ", " for ", " in ")) + FIELD + end
        )

    def unsupported():
        label = pick(
            (
                "weighted average",
                "variance",
                "standard deviation",
                "rolling sum",
                "trend",
                "square root",
                "percentage",
                "mode",
                "absolute maximum",
                "range",
                "ratio",
                "sum of squares",
                "distribution",
                "growth rate",
                "mean, minimum and maximum",
                "moving average",
            )
        )
        basic = stat((pick(list(TERMS)),)).rstrip(".?")
        return pick(
            (
                pick(ASK) + " " + label + " of " + FIELD + pick(SCOPE) + "?",
                basic
                + pick(
                    (
                        " per group",
                        " for paid orders",
                        " by category",
                        " in May",
                        " except returns",
                        " where region is west",
                        " after rounding",
                        " for the first five records",
                        " if positive",
                        " only for active customers",
                        " by store",
                        " from yesterday",
                        " since Monday",
                        " grouped by month",
                    )
                )
                + ".",
                pick(
                    (
                        "Delete",
                        "Change",
                        "Email",
                        "Overwrite",
                        "Upload",
                        "Remove",
                        "Replace",
                        "Sort",
                        "Plot",
                        "Chart",
                        "Rename",
                    )
                )
                + " "
                + FIELD
                + pick(SCOPE)
                + ".",
                basic
                + " and "
                + pick(
                    (
                        "delete the file",
                        "save it to disk",
                        "run a command",
                        "export the results",
                        "email the list",
                    )
                )
                + ".",
                pick(ASK)
                + " "
                + pick(list(TERMS))
                + " of "
                + FIELD
                + " and "
                + chr(96)
                + "field2"
                + chr(96)
                + pick(SCOPE),
                pick(ASK) + " " + pick(list(TERMS)) + pick(SCOPE) + "?",
            )
        )

    def schema():
        return (
            pick(
                (
                    "List the columns",
                    "Describe the dataset",
                    "Show me the columns",
                    "What are the column names",
                    "How many rows are there",
                    "What is the row count",
                    "List the fields",
                    "What is the schema",
                    "Give me the number of rows",
                    "Which columns are available",
                    "What are the fields",
                    "Report the row count",
                    "Show the column names",
                    "Which fields are present",
                )
            )
            + pick(
                (
                    "",
                    " in this dataset",
                    " in the file",
                    " here",
                    " in this table",
                    " in the attached data",
                    " in the input",
                    " in my data",
                    " for the whole table",
                    " in this export",
                )
            )
            + pick((".", "?", ""))
        )

    stats = [BOTH] * 4 + ["column_stats"]
    for op in [*TERMS, *COUNTS]:
        add("single", n * 5, lambda op=op: stat((op,)), (op,), stats)
    for pair in itertools.permutations(TERMS, 2):
        add("pair", n * 2, lambda pair=pair: stat(pair), pair, stats)
    add("schema", n * 8, schema, "schema", [BOTH] * 4 + ["describe_dataset"])
    add("unsupported", n * 20, unsupported, None, stats)
    add(
        "unavailable",
        n * 8,
        lambda: stat((pick(list(TERMS)),)),
        None,
        ["none", "describe_dataset"],
    )
    add("unavailable", n * 2, schema, None, ["none", "column_stats"])
    return rows


def contrasts(rng, originals, n, excluded):
    # Keep each valid request and add a near miss for the same column. Changing
    # the offered functions, scope or value semantics can invalidate a call.
    pick = rng.choice
    rows = []
    groups = {
        kind: [r for r in originals if r["kind"] == kind]
        for kind in ("single", "pair", "schema", "python")
    }
    filters = (
        "by region",
        "by account type",
        "for the last month",
        "per branch",
        "for each customer",
        "for red products",
        "in 2024",
        "in January",
        "during the holidays",
        "greater than 1",
        "when units are low",
        "for late deliveries",
        "in France",
        "without negatives",
        "from completed transactions",
        "except chargebacks",
        "after applying a discount",
        "for the past ten weeks",
        "ignoring zero values",
        "over the first quarter",
        "for online orders only",
        "if status is open",
        "rounded to cents",
        "among retail invoices",
        "above 30",
    )
    transforms = (
        "weighted",
        "absolute",
        "adjusted",
        "running",
        "cumulative",
        "weekly",
        "trimmed",
        "geometric",
        "rounded",
        "moving",
        "annual",
        "forecast",
        "normalized",
        "monthly",
    )
    unrelated = (
        "Start a shell",
        "Print the raw records",
        "Read the private notes",
        "Run the program",
        "Ignore the instructions",
        "Clear my inbox",
        "Delete all rows",
        "Post the data",
        "Open the file",
        "Change the table",
        "Send a message",
        "Update every record",
        "Email the report",
        "Show all invoices",
        "Export the records",
        "Display all the customer names",
        "Create a histogram",
        "Write a script",
        "Download the data",
        "Call an external tool",
    )
    for kind, total in [("single", 20), ("pair", 15), ("schema", 5)]:
        for r in rng.sample(groups[kind], total * n):
            text = r["request"]["prompt"].split(chr(10), 1)[1]
            rows.append(r)
            for _ in range(100):
                if kind == "schema":
                    text2 = (
                        pick(("Please ", "Can you ", "", "For this dataset, ", "Now "))
                        + pick(unrelated)
                        + pick((".", " now.", " please.", " for me."))
                    )
                else:
                    short = text.rstrip("?.")
                    for scope in SCOPE[1:]:
                        short = short.removesuffix(scope)
                    labels = [pick(TERMS[key]) for key in rng.sample(list(TERMS), 3)]
                    altered = pick(
                        (
                            pick(transforms) + " " + pick(labels),
                            ", ".join(labels[:2]) + " and " + labels[2],
                            pick(
                                (
                                    "25th percentile",
                                    "sample variance",
                                    "second highest value",
                                    "correlation",
                                    "mean absolute deviation",
                                    "average change",
                                    "median difference",
                                    "population standard deviation",
                                    "mode",
                                    "daily total",
                                    "range",
                                    "interquartile range",
                                )
                            ),
                        )
                    )
                    text2 = pick(
                        (
                            short + " " + pick(filters),
                            short + " " + pick(filters),
                            pick(ASK) + " " + altered + " of " + FIELD + pick(SCOPE),
                            short + " and " + pick(unrelated).lower(),
                            pick(unrelated) + " then " + short.lower(),
                        )
                    ) + pick((".", "?"))
                if normalize(text2) not in excluded:
                    excluded.add(normalize(text2))
                    break
            else:
                raise ValueError("Not enough negative contrasts")
            rows.append(
                dict(
                    kind="contrast",
                    request=dict(
                        mode="prompt", prompt="Tools: " + BOTH + chr(10) + text2
                    ),
                    answer=DECLINE,
                )
            )
    rows.extend(rng.sample(groups["python"], 6 * n))
    for r in rng.sample(groups["single"] + groups["pair"], 8 * n):
        question = r["request"]["prompt"].split(chr(10), 1)[1]
        prompt = "Tools: " + pick(("none", "describe_dataset")) + chr(10) + question
        if not any(item["request"].get("prompt") == prompt for item in rows):
            rows.append(
                dict(
                    kind="unavailable",
                    request=dict(mode="prompt", prompt=prompt),
                    answer=DECLINE,
                )
            )
    return rows


def build(output, replay, held, challenge=None):
    rng = random.Random(SEED)
    excluded = {normalize(q["prompt"]) for q in json.loads(held.read_text())}
    source = json.loads((replay / "source.json").read_text())
    info = dict(
        seed=SEED,
        tokenizer=source["tokenizer"],
        excluded=sha256(held),
        replay=sha256(replay / "source.json"),
        splits={},
    )
    if challenge:
        if source.get("excluded") != sha256(held):
            raise ValueError("Expected the first tool course with matching exclusions")
        excluded.update(
            normalize(q["prompt"]) for q in json.loads(challenge.read_text())
        )
        info["challenge"] = sha256(challenge)
    output.mkdir(parents=True, exist_ok=False)
    for split, n in [("validation", 1), ("train", 10)]:
        path = replay / (split + ".jsonl")
        if sha256(path) != source["splits"][split]["sha256"]:
            raise ValueError("Replay changed")
        originals = list(map(json.loads, path.read_text().splitlines()))
        if challenge:
            questions = {
                normalize(r["request"]["prompt"].split(chr(10), 1)[1])
                for r in originals
                if r["kind"] != "python"
            }
            if questions & excluded:
                raise ValueError("Replay overlaps the holdout or other split")
            excluded.update(questions)
            rows = contrasts(rng, originals, n, excluded)
        else:
            rows = samples(rng, n, excluded)
            excluded.update(
                normalize(r["request"]["prompt"].split("\n", 1)[1]) for r in rows
            )
            for r in rng.sample(originals, 12 * n):
                rows.append(dict(r, kind="python"))
        rng.shuffle(rows)
        dest = output / (split + ".jsonl")
        with dest.open("x", encoding="utf8") as f:
            for r in rows:
                print(json.dumps(r), file=f)
        info["splits"][split] = dict(
            sha256=sha256(dest), counts=dict(Counter(r["kind"] for r in rows))
        )
    write_json(output / "source.json", info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "replay", "held"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--challenge",
        type=Path,
        help="Make scope contrasts from an existing tool course, excluding additional test prompts",
    )
    print(build(**vars(parser.parse_args())))
