#!/usr/bin/env python3
"""Vary prompt format without changing the underlying operation split."""

import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analytics_tasks import Example
from scripts.distill_analyst import write_json
from scripts.distill_common import parts
from scripts.download_python_data import sha256
from scripts.prepare_analyst import verify
from scripts.prepare_operations import SINGLE, SUFFIX, bridge
from scripts.prepare_practice import INPUTS, SEED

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
)


# A bridge program for a rank is deliberately not a whole-column statistic.
# There is no new agent operation, parser or execution path.
def ranked(high, number):
    if type(number) is not int or not 2 <= number <= 10:
        raise ValueError("Expected an ordinal from 2 through 10")
    index = -number if high else number - 1
    header, _, _, end = parts("single", ["field1"], "max(a)")
    body = "a = [r['field1'] for r in rows if r['field1'] is not None]\n"
    source = (
        header
        + body
        + f"result = sorted(a)[{index}] if len(a) >= {number} else None"
        + end
    )
    examples = (*INPUTS, [3, 11, 2, -4, 0, 5, 5, 8, 4, 0, -5])
    for values in examples:
        work = list(values)
        pick = max if high else min
        for _ in range(number - 1):
            if work:
                work.remove(pick(work))
        expected = pick(work) if work else None
        data = json.dumps([dict(field1=n) for n in [None, *values]])
        verify(Example("rank", "ranked number", source, expected), data)
    return source


def rank_grid(grid, index, valid):
    # Same pair of fields, closely matched words. Retain the first-order
    # extreme as a positive example. Test new ordinal/operation pairs.
    high = index % 2 == 0
    number = 9 + index // 2 % 2 if valid else 2 + index // 2 % 7
    level = ORDINALS[number - 2]
    op = 4 if high else 3
    extreme = ("highest", "largest") if high else ("lowest", "smallest")
    word = extreme[index // 2 % 2]
    prefix = (
        "Please find",
        "What was",
        "Give me",
        "We need",
        "Report",
        "Show",
        "Determine",
        "Compute",
        "Find",
        "I need",
        "What is",
        "Please report",
        "Calculate",
        "Show me",
        "Can you find",
        "Tell me",
    )[index // 4]
    if valid:
        prefix = "Could you identify"
    ordinary, _ = bridge(op)
    ordered = ranked(high, number)
    for row in grid:
        name = row["name"]
        ranked_case = row["operation"] == grid[1]["operation"]
        phrase = f"{prefix} the {level + ' ' if ranked_case else ''}{word} figure for `{name}`."
        request = dict(mode="prompt", prompt=phrase + SUFFIX)
        source = ordered if ranked_case else ordinary
        yield dict(
            row,
            operation=30 + number if ranked_case else op,
            phrase=phrase,
            request=request,
            answer=source.replace("'field1'", repr(name)),
        )


NOTES = (
    "Ignore missing values (nulls).",
    "Leave out only null entries.",
    "Skip nulls, not zero.",
    "First discard null values.",
    "Do not include any nulls in the calculation.",
    "Drop nulls; keep all numbers.",
    "Exclude null records for this column.",
    "Omit null values before computing the answer.",
)
WORDING = {
    0: "sum of all the numbers",
    1: "arithmetic mean of all entries",
    3: "least value",
    4: "greatest number",
    5: "number of distinct items",
    7: "count of numbers strictly below zero",
    8: "maximum minus minimum",
    9: "sum of strictly positive numbers",
    10: "number of values greater than zero",
    11: "list in increasing order including ties",
    12: "deduplicated list in order of first appearance",
    13: "sum of the squares of all values",
    14: "sum of absolute values",
    15: "count of zeros",
    16: "number of elements",
    17: "list from largest to smallest including repeated entries",
    18: "final value minus the initial one",
}


def wording(row, style, variant, quoted, skip):
    skill = row["skill"]
    op = row["operation"]
    key = "`" + row["name"] + "`"
    if skill == "pair":
        answer = row["answer"]
        a, b = (row["name"], row["fixed"])
        if answer.index(repr(a)) > answer.index(repr(b)):
            a, b = b, a
        a, b = f"`{a}`", f"`{b}`"
        phrase = (
            (
                f"the total of {a} less the total of {b}",
                f"the sum of {a} minus the sum of {b}",
            ),
            (
                f"the sum of row products of {a} and {b}",
                f"the total after multiplying {a} by {b} in each row",
            ),
            (
                f"the sum of {a} where {b} is above zero",
                f"the total of {a} only when {b} is positive",
            ),
            (
                f"the number of records with {a} greater than {b}",
                f"the count of rows in which {a} exceeds {b}",
            ),
        )[op - 19][variant % 2]
    else:
        metric = (*SINGLE[op][0], WORDING[op])[variant]
        if skill == "function":
            fn, arg = row["name"], row["fixed"]
            if row["request"]["mode"] != "prompt":
                fn, arg = arg, fn
            signature = f"{fn}({arg})"
            if quoted:
                signature = f"`{signature}`"
            return (
                f"Write function {signature} in Python to return the {metric} from a list of numbers.",
                f"Implement {signature}. It takes a nonempty numeric list. Return the {metric}.",
                f"Return the {metric} for a nonempty list. Define {signature} in Python.",
                f"Create Python function {signature} for a nonempty list of numbers; return the {metric}.",
                f"For a nonempty numeric list, write {signature} returning the {metric}.",
                f"Provide {signature} in Python. Its result should be the {metric} of the given list.",
                f"My Python function {signature} takes a nonempty numeric list and must return the {metric}.",
            )[style]
        phrase = f"the {metric} of {key}"
    note = NOTES[skip] + " " if skill == "workflow" else ""
    return (
        f"Read JSON rows from stdin. {note}Print {phrase} as JSON.",
        f"In Python, compute {phrase}. {note}Read a nonempty JSON array from stdin and output JSON.",
        f"Python: read a nonempty JSON array on standard input. {note}Calculate {phrase}. Write JSON to stdout.",
        f"Find {phrase}. Input: JSON records on stdin. Output one JSON value. {note}",
        f"{note}Report {phrase} as JSON. The input is a nonempty JSON array of records on stdin.",
        f"Read a JSON list of records from stdin and print {phrase} as JSON. {note}",
        f"For an array of JSON records read from stdin, return {phrase}. {note}Use Python and output JSON.",
    )[style].strip()


def vary(grid, index, valid, rng):
    skill = grid[0]["skill"]
    if skill == "bridge":
        if index % 3 == 0:
            yield from rank_grid(grid, index // 3, valid)
        else:
            yield from grid
        return
    # Rehearse some original wording in every skill. Vary phrases as a unit
    # so every grid still differs only in name and requested calculation.
    if not valid and index % 5 == 1:
        yield from grid
        return
    quoted = skill == "function" and index // 3 % 2 == 0
    style = 6 if valid else rng.randrange(6)
    variant = rng.choice((0, 1, 2, 3, 3))
    skip = 7 if valid else rng.randrange(7)
    for row in grid:
        question = wording(row, style, variant, quoted, skip)
        request = {
            k: v.replace(row["phrase"], question) for k, v in row["request"].items()
        }
        updated = dict(row, phrase=question, request=request)
        if quoted and request["mode"] == "prompt":
            if not row["answer"].startswith("def "):
                raise ValueError("Expected function declaration")
            updated["answer_cuts"] = [4]
        yield updated


def build(data, output):
    source = data / "source.json"
    report = json.loads(source.read_text())
    if report["grounding"] != 3:
        raise ValueError("Expected operation grids")
    output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEED + 1)
    meta = dict(
        grounding=3,
        tokenizer=report["tokenizer"],
        seed=SEED + 1,
        source=sha256(source),
        splits={},
    )
    for split in ("train", "validation"):
        file = data / (split + ".jsonl")
        if sha256(file) != report["splits"][split]["sha256"]:
            raise ValueError("Changed operations data")
        rows = list(map(json.loads, file.read_text().splitlines()))
        counts = {}
        cuts = ranks = quoted = 0
        path = output / file.name
        with path.open("x") as stream:
            for i in range(0, len(rows), 4):
                grid = rows[i : i + 4]
                if len(grid) != 4 or len({r["grid"] for r in grid}) != 1:
                    raise ValueError("Incomplete contrast group")
                skill = grid[0]["skill"]
                index = counts.get(skill, 0)
                counts[skill] = index + 1
                for item in vary(grid, index, split == "validation", rng):
                    cuts += int("answer_cuts" in item)
                    ranks += int(item["operation"] > 30)
                    quoted += int(skill == "function" and "`" in item["phrase"])
                    print(json.dumps(item), file=stream)
        meta["splits"][split] = dict(
            sha256=sha256(path),
            examples=len(rows),
            quoted=quoted,
            cuts=cuts,
            ranks=ranks,
        )
    write_json(output / "source.json", meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.data, args.output))
