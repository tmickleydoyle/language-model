#!/usr/bin/env python3
"""Cross reviewed analyst requests with verified Python and tool-compatible scripts."""

import argparse
import itertools
import json
import math
import random
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.tokenizer_hf import HFTokenizer
from scripts.analytics_tasks import Example
from scripts.distill_analyst import write_json
from scripts.distill_common import contracts, fixtures, parts
from scripts.download_python_data import sha256
from scripts.prepare_analyst import verify
from scripts.prepare_grounding import example
from scripts.prepare_local_teacher import OPERATIONS, collect, names, paired
from scripts.prepare_practice import INPUTS, SEED, requests

# Indices match the sequence of calculation prompts in the local review file.
BRIDGE = (0, 1, 2, 3, 4, 16, 22, 7)
SINGLE = {
    i: OPERATIONS[j]
    for i, j in enumerate(
        (0, 3, None, 2, 1, 5, None, 9, 6, 11, 10, 13, 15, None, 12, 8, 4, 14, 7)
    )
    if j is not None
}
SINGLE[13] = (
    ("sum of squares", "total of squared values", "sum of each number squared"),
    "sum(x * x for x in {v})",
    lambda a: math.fsum(n**2 for n in a),
)
PAIR_IDS = (19, 20, 21, 22)
SUFFIX = (
    " Read a nonempty JSON array of records from stdin and print the result as JSON."
)
LANGUAGE = re.compile(r"[A-Za-z][a-zA-Z0-9 ,:.'?>-]{8,120}")
# Supplement thin or unusable batches with local paraphrases, without retries.
EXTRA = {
    5: (
        "How many different entries does FIELD have?",
        "Count unique values for FIELD.",
        "Give the number of different readings in FIELD.",
    ),
    6: ("Count the nulls in FIELD.", "How many records have a missing FIELD?"),
    7: ("How many entries of FIELD are negative?", "Count negative numbers in FIELD."),
    18: (
        "For FIELD subtract the first value from the last.",
        "Return the last minus first value in FIELD.",
        "Report net change in FIELD, last entry less the first.",
        "Find the final FIELD value minus the initial one.",
    ),
    21: (
        "Sum FIRST where SECOND is positive.",
        "Total FIRST for records in which SECOND exceeds zero.",
        "Add up FIRST when SECOND is greater than zero.",
        "Sum FIRST if SECOND > 0.",
        "Give the total FIRST for positive SECOND entries.",
    ),
}
CONTEXT = (
    "",
    "For this export, ",
    "Across the data, ",
    "For our weekly review, ",
    "I have a ledger. ",
    "For the report, ",
    "Using all records, ",
    "For planning, ",
    "In this file, ",
    "For the audit, ",
    "I have the figures. ",
    "For my summary, ",
)


def reviewed(cache, review, teacher, blocked):
    """Require explicit approval of both the batch bytes and each sentence index."""
    pools = {i: set(EXTRA.get(i, ())) for i in range(23)}
    for batch in review:
        i = batch["index"]
        path = cache / f"{i:03}.json"
        if not 0 <= i < 46 or sha256(path) != batch["sha256"]:
            raise ValueError("Unreviewed operation batch")
        row = json.loads(path.read_text())
        request = path.with_suffix(".request.json")
        if (
            row["index"] != i
            or row["done_reason"] != "stop"
            or row["request_sha256"] != sha256(request)
            or (row["model"], row["digest"]) != teacher
            or json.loads(request.read_text())["model"] != teacher[0]
        ):
            raise ValueError("Changed operation request or teacher")
        queries = json.loads(row["response"])["queries"]
        op = i % 23
        marks = ["FIRST", "SECOND"] if op in PAIR_IDS else ["FIELD"]
        for j in batch["slots"]:
            question = queries[j]
            if (
                not LANGUAGE.fullmatch(question)
                or re.findall(r"\b(?:FIRST|SECOND|FIELD)\b", question) != marks
            ):
                raise ValueError(f"Invalid reviewed request: {i}/{j}")
            if question[-1] not in ".?":
                question += "."
            pools[op].add(question)
    for op, items in pools.items():
        available = sorted(q for q in items if normalized(q) not in blocked)
        if len(available) < 3:
            raise ValueError(f"Not enough reviewed wording for {op}")
        pools[op] = available
    return pools


def normalized(text):
    return re.sub("[^a-z0-9]", "", text.lower())


def bridge(op):
    kind, label, ref, expr, *_ = tuple(contracts())[BRIDGE[op]]
    source = "".join(parts(kind, ["field1"], expr))
    checks = 0
    for data, want in fixtures(kind, ref, ["field1"]):
        verify(Example("bridge", label, source, want), data)
        checks += 1
    return source, checks


def program(skill, mode, op, first, second, question):
    # Only fixed, local recipes enter verify(). Substitute data after all checks.
    if skill == "bridge":
        source, checks = bridge(op)
        return (
            dict(mode="prompt", prompt=question + SUFFIX),
            source.replace("'field1'", repr(first)),
            checks,
        )
    if skill == "pair":
        _, head, body, tail = paired(op - 19)
        body = body.replace("'left_amount'", repr(first)).replace(
            "'right_amount'", repr(second)
        )
    else:
        words, recipe, oracle = SINGLE[op]
        if skill == "function" and (recipe.startswith("{v}") or " {v}" in recipe):
            recipe = recipe.replace("{v}", "({v})")
        _, sample = example(
            skill, "local_input", "local_fixed", True, (words, recipe, oracle), 0
        )
        head = sample[2].split("\n", 1)[1]
        body, tail = sample[-2:]
        head = head.replace("local_input", first).replace("local_fixed", second or "")
        body = body.replace("local_input", first).replace("local_fixed", second or "")
    prefix = "# " + question + "\n" + head
    request, answer = requests(
        (question, head + body + tail, prefix, body + tail, prefix, body, tail)
    )[mode]
    return request, answer, len(INPUTS)


def prompt(skill, first, second, wording, style, op):
    if skill == "function":
        signature = f"{first}({second})"
        phrase = SINGLE[op][0][min(style, 2)]
        action = wording.replace("FIELD", "the list")
        return (
            f"Write Python function {signature} to return the {phrase} of a nonempty numeric list.",
            f"Implement {signature}. Given a nonempty list of numbers, return the {phrase}.",
            f"Given a nonempty list, define {signature} in Python. {action} Return the answer.",
            f"Supply {signature} for a nonempty list of numbers. It should return the {phrase}.",
        )[style]
    question = (
        wording.replace("FIELD", f"`{first}`")
        .replace("FIRST", f"`{first}`")
        .replace("SECOND", f"`{second}`")
    )
    if skill == "bridge":
        return question
    if skill == "workflow":
        skip = (
            "Ignore nulls.",
            "Skip null values.",
            "Discard missing values but retain zeros.",
            "Omit any null entries.",
        )[style]
        question = skip + " " + question if style % 2 else question + " " + skip
        question += " At least one number remains."
    return (
        f"Read JSON rows from stdin. {question} Output JSON.",
        f"{question} Read a nonempty JSON list of records on stdin and print JSON.",
        f"In Python, read a JSON array on standard input. {question} Write one JSON result.",
        f"Process a JSON array from stdin. {question} Print your answer as JSON.",
    )[style]


def contrasts(indices, valid):
    return [
        (a, b)
        for a, b in itertools.combinations(sorted(indices), 2)
        if (b - a == 2 if a >= 19 else b - a in (4, 13)) == valid
    ]


def build(vocabulary, cache, review, output, tok, rounds=64, validation_rounds=4):
    if min(rounds, validation_rounds) < 1:
        raise ValueError("Expected positive rounds")
    spec = json.loads(review.read_text())
    used = set(spec["reserved"]) | {"local_input", "local_fixed", "field1", "field2"}
    blocked = set(spec["blocked"])
    pools, teacher, sources = collect(vocabulary, set())
    words = reviewed(cache, spec["batches"], teacher, blocked)
    rng = random.Random(SEED)
    for variants in words.values():
        rng.shuffle(variants)
    total = rounds + validation_rounds
    funcs = names(pools["functions"], used, 4 * total, rng)
    fields = names(pools["fields"], used, 26 * total + 6 * validation_rounds, rng)
    for i, field in enumerate(fields):
        if i % 5 == 0:
            new = rng.choice(("monthly_", "unit_", "prior_", "peak_")) + field
        elif i % 7 == 0:
            new = field.split("_")[0] + str(rng.randrange(1, 100))
        else:
            continue
        if new not in used:
            fields[i] = new
            used.add(new)
    metadata = dict(
        grounding=3,
        tokenizer=tok.fingerprint,
        teacher=teacher,
        seed=SEED,
        review=sha256(review),
        sources=sources,
        phrases={str(k): len(v) for k, v in words.items()},
        splits={},
    )
    output.mkdir(parents=True, exist_ok=False)
    for split, count in (("train", rounds), ("validation", validation_rounds)):
        valid = split == "validation"
        path = output / (split + ".jsonl")
        choices = {}
        for kind, indices in (
            ("single", SINGLE),
            ("pair", PAIR_IDS),
            ("bridge", range(len(BRIDGE))),
        ):
            pairs = contrasts(indices, valid)
            rng.shuffle(pairs)
            choices[kind] = itertools.cycle(pairs)
        grids = checks = 0
        seen = set()
        with path.open("x", encoding="utf-8") as stream:
            for n in range(count):
                for skill, mode in itertools.product(
                    ("basic", "workflow", "function", "pair", "bridge"), range(3)
                ):
                    if skill == "bridge" and not valid:
                        keys = ("field1", "field2")
                    else:
                        pool = funcs if skill == "function" and mode == 0 else fields
                        keys = (pool.pop(), pool.pop())
                    fixed = None
                    reverse = False
                    if skill == "function":
                        fixed = (fields if mode == 0 else funcs).pop()
                        reverse = mode != 0
                    if skill == "pair":
                        fixed = fields.pop()
                        reverse = n % 2 == 1
                    ops = next(choices.get(skill, choices["single"]))
                    style = 3 if valid else rng.randrange(3)
                    variants = {}
                    for op in ops:
                        options = words[op][-2:] if valid else words[op][:-2]
                        if skill == "bridge":
                            variants[op] = agent_wording(options, seen, blocked, rng)
                        else:
                            variants[op] = rng.choice(options)
                    for name, op in itertools.product(keys, ops):
                        a, b = (fixed, name) if reverse else (name, fixed)
                        phrase = prompt(skill, a, b, variants[op], style, op)
                        request, answer, checked = program(
                            skill, 0 if skill == "bridge" else mode, op, a, b, phrase
                        )
                        checks += checked
                        row = dict(
                            grid=f"{split}-{grids}",
                            skill=skill,
                            name=name,
                            fixed=fixed,
                            operation=op,
                            phrase=phrase,
                            request=request,
                            answer=answer,
                        )
                        print(json.dumps(row), file=stream)
                    grids += 1
        metadata["splits"][split] = dict(
            sha256=sha256(path), grids=grids, examples=4 * grids, checks=checks
        )
    write_json(output / "source.json", metadata)
    return metadata


def agent_wording(options, seen, blocked, rng):
    # Vary context only after using unprefixed requests. No repeated bound inputs.
    for context in CONTEXT:
        shuffled = list(options)
        rng.shuffle(shuffled)
        for question in shuffled:
            candidate = context + question
            key = normalized(candidate)
            if key not in seen and key not in blocked:
                seen.add(key)
                return candidate
    raise ValueError("Exhausted distinct agent wording")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vocabulary", "cache", "review", "output", "tokenizer"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = build(
        args.vocabulary,
        args.cache,
        args.review,
        args.output,
        HFTokenizer(args.tokenizer),
    )
    print(report["splits"])


if __name__ == "__main__":
    main()
