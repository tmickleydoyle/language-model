#!/usr/bin/env python3
"""Vary request context and contrast grouped reports with two-column arithmetic."""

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
from scripts.prepare_breadth import catalog, sample
from scripts.prepare_cleaning import POLICY, review_batches
from scripts.prepare_local_teacher import collect, names
from scripts.prepare_operations import PAIR_IDS, SINGLE, program
from scripts.prepare_practice import SEED

# A second way to describe each result, keyed by family and position in catalog().
REQUIREMENTS = (
    (
        "Keep only multiples of two, preserving order and repetitions.",
        "Filter out even values. Keep the odd ones in the order supplied.",
        "Add the entries together. Return zero when there are none.",
        "Square each number separately and return a list in the same order.",
        "Square each number and return one total across those squares.",
        "Filter to values below zero without sorting them.",
        "Give back the sequence as a list in reverse order.",
        "Add only the negative numbers, retaining their signs. Return zero if there are none.",
        "Return the initial element, falling back to None for an empty input.",
        "Return the final element, falling back to None for an empty input.",
        "Remove repeats, sort from low to high and return a list.",
        "Count how many numbers divide evenly by two, counting repeats.",
        "Replace each entry by its absolute value in the returned list.",
        "Drop all zero entries and keep everything else in order.",
        "Return a list containing twice each number, in order.",
    ),
    (
        "Make all letters lowercase. Do not change punctuation or spaces.",
        "Make all letters uppercase. Leave other characters intact.",
        "Strip the outer whitespace, leaving the middle of the text untouched.",
        "Split into a list of words using whitespace as the delimiter. Omit empty tokens.",
        "Count all characters, including punctuation and whitespace.",
        "Count only capital letters in the text.",
        "Count individual digit characters, not whole numbers.",
        "Discard every character except letters. Return the remaining text in order.",
        "Read the characters backwards and return one string.",
        "Trim the ends and reduce each run of whitespace to one ordinary space.",
        "Count words separated by whitespace, ignoring empty pieces.",
        "Remove every whitespace character, including internal spaces.",
        "Return the characters in increasing order as a list, keeping duplicates.",
    ),
    (
        "For every entry, return its length. The result must be a list in input order.",
        "Convert every item to uppercase in the result list. Keep all entries in order.",
        "Trim whitespace at both ends of each item individually. Keep empty strings.",
        "Add up the character counts across all items and return one number.",
        "Join the items into one piece of text with a comma as separator and no added spaces.",
        "Drop empty strings only, leaving the rest in the same sequence.",
        "Change all entries to lowercase and return them as a list in order.",
        "Keep the first occurrence of each distinct string without sorting.",
        "Sort the strings in ascending order without removing repeats.",
    ),
    (
        "Total all of the mapped numbers. An empty mapping gives zero.",
        "Make a list of keys in the order they were inserted.",
        "Make a list of values in insertion order, keeping repeats.",
        "Extract the keys and return them as a sorted list, smallest first.",
        "Keep every key and multiply the corresponding value by two in a new mapping.",
        "Find the greatest value. If there are no entries return None.",
        "Return the number of entries, even if some values are identical.",
        "List only keys whose values are strictly positive, retaining insertion order.",
        "Find the least value. Return None for an empty mapping.",
    ),
    (
        "Flatten all the rows into one list without reordering or deduplicating.",
        "List the element counts of the individual rows in turn, including empty rows.",
        "Compute a separate total for each row. Return the list of totals, using zero for empty rows.",
        "Sum everything across all rows and return one number.",
        "Count how many elements there are altogether across the rows.",
        "Discard inner lists of length zero. Keep the others in order.",
    ),
)

PAIR_ACTION = (
    "Subtract the total for the second column from the total for the first.",
    "Multiply the two numbers on each row and add up the products.",
    "Add up the first column only where the second is greater than zero.",
    "Count records where the first number is strictly larger than the second.",
)


def routine(row, bank, style, variant):
    family, op = divmod(row["operation"], 1000)
    kind = row["axis"] if family else "a nonempty list of numbers"
    sig = re.search(r"`?\w+\(\w+\)`?", row["phrase"])[0]
    if family:
        words = bank[kind][op][0]
        action = REQUIREMENTS[family - 1][op]
    else:
        words = SINGLE[op][0]
        action = f"Return the {words[0]} of the input."
    if variant < 3:
        action = f"Return the {words[variant]}."
    return (
        f"Write a Python function {sig}. Its only argument is {kind}. {action} Return the result rather than printing it.",
        f"I have {kind}. {action} The Python function must be named as follows: {sig}.",
        f"Implement {sig} for our reporting library. The input is {kind}. {action}",
        f"Please define {sig} in Python. Given {kind}, perform the following task. {action} Do not modify the input.",
        f"For an input of type {kind}, write {sig}. {action} Use only built-in Python features.",
        f"The next step in a data pipeline calls {sig} with {kind}. {action} Provide just the function.",
        f"Code {sig} in Python. This function receives {kind} as its argument. {action} Do not read from standard input.",
    )[style]


def script(skill, op, fields, bank, terms, style, variant):
    first = f"`{fields[0]}`"
    if skill in ("pair", "report"):
        second = f"`{fields[1]}`"
        if skill == "report":
            metric = bank["report"][op - 6000][0][variant % 3]
            schema = (
                f"Each row has a text category {first} and a numeric measure {second}."
            )
            action = (
                f"Group the data by category. For each one compute the {metric} of the measure. Return a JSON object with the categories as keys.",
                f"Map each category to the {metric} of its numbers. Output a single dictionary as JSON.",
                f"I want the {metric} for every group, keyed by category in a JSON object.",
            )[variant % 3]
        else:
            schema = f"Each row has two numeric columns, {first} followed by {second}."
            action = PAIR_ACTION[op - 19] + " Output one JSON number."
            if variant < 3:
                schema = "Both fields are numeric."
                action = (
                    terms[op].replace("FIRST", first).replace("SECOND", second)
                    + " Output one JSON number."
                )
    else:
        schema = "The values are numeric."
        if skill == "workflow":
            schema = (
                "Values may be numbers or null. "
                + terms[POLICY]
                + " Some numbers remain."
            )
        action = terms[op % 100].replace("FIELD", first) + " Output the answer as JSON."
    read = "Read a nonempty JSON array of records from stdin."
    return (
        f"Write a Python script. {read} {schema} {action}",
        f"For the monthly closing report, {read.lower()} {schema} {action} Print only the result.",
        f"We have an export for review. {schema} {action} Read records from stdin as a nonempty JSON list, and print to stdout.",
        f"In Python, process a nonempty JSON list of rows on standard input. {schema} {action} Do not round the result.",
        f"Produce a single-file Python solution using the standard library. {read} {schema} {action} Print to standard output.",
        f"{read} {schema} Our team needs the following calculation. {action} Use Python and print no extra text.",
        f"We need a Python script for reconciliation. {schema} {read} {action} Print the requested output only.",
    )[style]


def wording(pools, rng):
    return {op: rng.choice(terms) for op, terms in pools.items()}


def contextualize(grid, bank, terms, style, variant):
    for row in grid:
        old = row["phrase"]
        if row["skill"] == "function":
            phrase = routine(row, bank, style, variant)
        else:
            fields = re.findall(r"`(\w+)`", old)
            phrase = script(
                row["skill"], row["operation"], fields, bank, terms, style, variant
            )
        request = {k: v.replace(old, phrase) for k, v in row["request"].items()}
        yield dict(row, phrase=phrase, request=request)


def cross(bank, pools, fields, split, rounds, rng):
    valid = split == "validation"
    pairs = [
        (6000 + i, op)
        for i in range(len(bank["report"]))
        for op in PAIR_IDS
        if ((i + op) % 4 == 0) == valid
    ]
    rng.shuffle(pairs)
    for i in range(3 * rounds):
        mode = i % 3
        fixed, a, b = fields.pop(), fields.pop(), fields.pop()
        style = 6 if valid else rng.randrange(6)
        variant = rng.randrange(6)
        terms = wording(pools, rng)
        for name, op in itertools.product((a, b), pairs[i % len(pairs)]):
            first, second = (name, fixed) if (i // 3) % 2 else (fixed, name)
            skill = "pair" if op in PAIR_IDS else "report"
            phrase = script(skill, op, (first, second), bank, terms, style, variant)
            if skill == "pair":
                request, answer, _ = program(skill, mode, op, first, second, phrase)
            else:
                template, request, answer = sample(
                    "report",
                    bank["report"][op - 6000],
                    first,
                    second,
                    style,
                    variant % 3,
                    False,
                    mode,
                )
                request = {k: v.replace(template, phrase) for k, v in request.items()}
            yield dict(
                grid=f"schema-{split}-{i}",
                axis="schema",
                name=name,
                fixed=fixed,
                skill=skill,
                operation=op,
                phrase=phrase,
                request=request,
                answer=answer,
            )


def build(
    data,
    vocabulary,
    cache,
    review,
    exclude,
    output,
    tok,
    rounds=192,
    validation_rounds=12,
):
    base = json.loads((data / "source.json").read_text())
    tok.check_fingerprint(base["tokenizer"], str(data))
    bank = catalog()
    if (
        base["grounding"] != 1
        or base["skills"] != {k: len(v) for k, v in bank.items()}
        or min(rounds, validation_rounds) < 1
    ):
        raise ValueError("Expected verified breadth grids and positive rounds")
    pools, teacher, sources = collect(vocabulary, set())
    if list(teacher) != list(base["teacher"]) or sources != base["sources"]:
        raise ValueError("Vocabulary cache changed")
    spec = json.loads(review.read_text())
    reserved = set(json.loads(exclude.read_text()))
    used = reserved | set(spec["reserved"])
    splits = {}
    for split in ("train", "validation"):
        path = data / (split + ".jsonl")
        if sha256(path) != base["splits"][split]["sha256"]:
            raise ValueError("Changed breadth split")
        rows = list(map(json.loads, path.read_text().splitlines()))
        ids = {r[k] for r in rows for k in ("name", "fixed") if r[k]}
        if ids & reserved:
            raise ValueError("Reserved name in breadth data")
        used.update(ids)
        splits[split] = rows
    seed = SEED + 293
    rng = random.Random(seed)
    fields = names(pools["fields"], used, 9 * (rounds + validation_rounds), rng)
    meta = dict(
        grounding=1,
        tokenizer=tok.fingerprint,
        teacher=teacher,
        seed=seed,
        source=sha256(data / "source.json"),
        review=sha256(review),
        exclude=sha256(exclude),
        splits={},
    )
    output.mkdir(parents=True, exist_ok=False)
    for split, rows in splits.items():
        valid = split == "validation"
        terms = review_batches(cache, spec["batches"], teacher, split)
        mixed = []
        replay = 0
        for _, group in itertools.groupby(rows, lambda r: r["grid"]):
            grid = list(group)
            if len(grid) != 4:
                raise ValueError("Expected contiguous contrast grids")
            if not valid and rng.randrange(8) == 0:
                mixed.extend(grid)
                replay += 4
            else:
                style = 6 if valid else rng.randrange(6)
                mixed.extend(
                    contextualize(
                        grid, bank, wording(terms, rng), style, rng.randrange(6)
                    )
                )
        count = validation_rounds if valid else rounds
        mixed.extend(cross(bank, terms, fields, split, count, rng))
        path = output / (split + ".jsonl")
        with path.open("x") as f:
            for r in mixed:
                print(json.dumps(r), file=f)
        meta["splits"][split] = dict(
            examples=len(mixed), replay=replay, schema=12 * count, sha256=sha256(path)
        )
    write_json(output / "source.json", meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "data",
        "vocabulary",
        "cache",
        "review",
        "exclude",
        "output",
        "tokenizer",
    ):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = vars(parser.parse_args())
    print(build(tok=HFTokenizer(args.pop("tokenizer")), **args)["splits"])
