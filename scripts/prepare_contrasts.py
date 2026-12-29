#!/usr/bin/env python3
"""Rephrase complete calculation grids with reviewed local teacher text."""

import argparse
import itertools
import json
import random
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.tokenizer_hf import HFTokenizer
from scripts.distill_analyst import write_json
from scripts.download_python_data import sha256
from scripts.generate_local_teacher import CONTRAST_OPS, DIGEST, MODEL, contrasts
from scripts.prepare_practice import SEED

# Fixed wording for four unusable teacher responses. The final phrase in
# each pool is for validation only.
FALLBACK = {
    3005: (
        "Remove empty strings only.",
        "Drop strings of length zero.",
        "Keep nonempty strings in order.",
    ),
    6001: (
        "Find the mean for each group.",
        "Average the measurements within each group.",
        "Compute the arithmetic mean per category.",
    ),
    6006: (
        "Sort the measurements within each group in ascending order.",
        "List each group's values from low to high.",
    ),
    6007: (
        "Sum positive values for each group.",
        "Add values above zero within each category.",
    ),
}


def reviewed(cache, batches):
    pools = dict(FALLBACK)
    for batch in batches:
        i = batch["index"]
        path = cache / f"{i:03}.json"
        req = path.with_suffix(".request.json")
        if not 0 <= i < len(CONTRAST_OPS) or sha256(path) != batch["sha256"]:
            raise ValueError("Unreviewed response")
        row = json.loads(path.read_text())
        if (
            row["index"] != i
            or row["done_reason"] != "stop"
            or row["model"] != MODEL
            or row["digest"] != DIGEST
            or row["request_sha256"] != sha256(req)
            or json.loads(req.read_text()) != contrasts(i)
        ):
            raise ValueError("Unexpected teacher request or response")
        queries = json.loads(row["response"])["queries"]
        op = CONTRAST_OPS[i]
        if op in pools or len(queries) != 8:
            raise ValueError("Expected one batch per operation")
        choices = set()
        for slot in batch["slots"]:
            if type(slot) is not int or not 0 <= slot < len(queries):
                raise ValueError("Invalid sentence index")
            text = queries[slot].strip().replace("‑", "-").replace("’", "'")
            if not re.fullmatch(r"[A-Za-z][a-zA-Z0-9 .,'-]{10,164}", text):
                raise ValueError(f"Expected a reviewed English sentence: {i}/{slot}")
            choices.add(text if text.endswith(".") else text + ".")
        if len(choices) < 2:
            raise ValueError("Need disjoint validation wording")
        pools[op] = sorted(choices)
    return pools


def rephrase(row, action, style):
    old = row["phrase"]
    skill = row["skill"]
    if skill == "function":
        sig = re.search(r"`?\w+\(\w+\)`?", old)[0]
        result = {
            3000: "a list of integers",
            3003: "one integer",
            3004: "a single string",
        }.get(row["operation"], "a list of strings")
        phrase = (
            f"Write a Python function {sig} accepting a list of strings. {action} Return {result}.",
            f"Implement {sig}. The input is a list of strings, possibly empty. {action} The result must be {result}.",
            f"I have a list of strings. {action} Define {sig} and return {result}.",
            f"Write {sig} in Python. {action} The argument is a list of strings. The output should be {result}.",
            f"Create the Python function {sig} for a list of strings. {action} Do not mutate the input. Return {result}.",
            f"In Python, given a list of strings, implement {sig}. {action} Return {result} without printing anything.",
        )[style]
    else:
        keys = re.findall(r"`(\w+)`", old)
        first = f"`{keys[0]}`"
        result = "a single JSON number"
        if skill == "report":
            schema = f"Each row contains a group label {first} and a numeric value `{keys[1]}`."
            result = "a JSON object keyed by group"
        elif skill == "pair":
            schema = f"The numeric fields are {first} and `{keys[1]}`, in that order."
        elif skill == "workflow":
            schema = f"The column {first} may contain nulls. Skip nulls. At least one number remains."
        else:
            schema = f"Each record has one numeric field {first}."
        read = "Read a nonempty JSON array of rows from stdin."
        phrase = (
            f"Write a Python script. {read} {schema} {action} Print {result}.",
            f"For a Python reporting job, {read.lower()} {schema} {action} Print {result} without rounding.",
            f"{schema} {action} Write a script that reads a nonempty JSON array of records on stdin and prints {result}.",
            f"Using Python, process a nonempty JSON list of records on standard input. {schema} Print {result}. {action}",
            f"{read} {action} {schema} Print {result} to stdout using Python.",
            f"Write Python for a data check. {schema} {read} {action} The output must be {result}.",
        )[style]
    request = {k: v.replace(old, phrase) for k, v in row["request"].items()}
    return dict(row, phrase=phrase, request=request)


def operation(row):
    return row["operation"] % 100 if row["skill"] == "workflow" else row["operation"]


def build(data, cache, review, output, tok):
    parent = json.loads((data / "source.json").read_text())
    tok.check_fingerprint(parent["tokenizer"], str(data))
    if parent["grounding"] != 1 or tuple(parent["teacher"]) != (MODEL, DIGEST):
        raise ValueError("Wrong teacher or grid format")
    spec = json.loads(review.read_text())
    pools = reviewed(cache, spec["batches"])
    reserved = set(spec["reserved"])
    rng = random.Random(SEED + 746)
    meta = dict(
        grounding=1,
        teacher=parent["teacher"],
        tokenizer=tok.fingerprint,
        source=sha256(data / "source.json"),
        review=sha256(review),
        splits={},
    )
    output.mkdir(parents=True, exist_ok=False)
    for split in ("train", "validation"):
        valid = split == "validation"
        src = data / (split + ".jsonl")
        if sha256(src) != parent["splits"][split]["sha256"]:
            raise ValueError("Changed parent examples")
        rows = []
        replay = 0
        for _, it in itertools.groupby(
            map(json.loads, src.read_text().splitlines()), lambda x: x["grid"]
        ):
            grid = list(it)
            if len(grid) != 4:
                raise ValueError("Incomplete grid")
            # Keep complete contrasts; never change the answer or split.
            ops = {operation(r) for r in grid}
            supported = (
                all(
                    r["skill"] != "function" or 3000 <= operation(r) < 3009
                    for r in grid
                )
                and ops <= pools.keys()
            )
            if not supported:
                if valid or rng.randrange(5) == 0:
                    rows.extend(grid)
                    replay += 4
                continue
            choices = {
                op: (pools[op][-1] if valid else rng.choice(pools[op][:-1]))
                for op in sorted(ops)
            }
            style = 5 if valid else rng.randrange(5)
            rows.extend(rephrase(r, choices[operation(r)], style) for r in grid)
        path = output / (split + ".jsonl")
        with path.open("x") as f:
            for row in rows:
                if reserved & {row["name"], row["fixed"]}:
                    raise ValueError("Reserved name")
                print(json.dumps(row), file=f)
        meta["splits"][split] = dict(
            sha256=sha256(path), examples=len(rows), replay=replay
        )
    write_json(output / "source.json", meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "cache", "review", "output", "tokenizer"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = vars(parser.parse_args())
    print(build(tok=HFTokenizer(args.pop("tokenizer")), **args)["splits"])
