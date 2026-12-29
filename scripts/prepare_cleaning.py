#!/usr/bin/env python3
"""Train operation, null handling and number-of-input choices as separate contrasts."""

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
from scripts.generate_local_teacher import CLEAN_OPS, CLEAN_TOPICS, cleaning
from scripts.prepare_formats import WORDING, wording
from scripts.prepare_local_teacher import collect, names
from scripts.prepare_operations import PAIR_IDS, SINGLE, contrasts, program
from scripts.prepare_practice import SEED

# Clean versions of the same calculation are distinct training targets.
NULL_OFFSET = 100
POLICY = "skip"
MODES = ("prompt", "prefix", "infill")
AXES = (
    ("policy",) * 3
    + ("workflow",) * 3
    + ("pair",) * 3
    + ("columns",) * 2
    + ("basic",)
    + ("function",) * 3
)
PAIR_TEXT = (
    (
        "the sum of FIRST minus the sum of SECOND",
        "the total of FIRST less the total of SECOND",
    ),
    (
        "the sum of products of FIRST and SECOND",
        "the sum of FIRST times SECOND across rows",
    ),
    (
        "the sum of FIRST when SECOND is positive",
        "the total of FIRST where SECOND is greater than zero",
    ),
    (
        "the count of rows where FIRST exceeds SECOND",
        "the number of records where FIRST is greater than SECOND",
    ),
)


def review_batches(cache, approvals, teacher, split):
    """Read only manually approved sentences from pinned requests. Never execute them."""
    pools = {op: set() for op in (*CLEAN_OPS, POLICY)}
    # The local teacher sometimes renders both endpoints as FIELD,
    # which loses the requested direction. Do not repair its output.
    pools[18].update(
        (
            "Subtract the first value from the last value of FIELD.",
            "Report the net change in FIELD, last minus first.",
            "Give the final value of FIELD minus its initial value.",
        )
    )
    pools[21].update(
        (
            "Sum FIRST only for records with positive SECOND.",
            "Add FIRST for every row where SECOND is greater than zero.",
            "Find the total of FIRST when SECOND exceeds zero.",
        )
    )
    seen = set()
    for batch in approvals:
        i = batch["index"]
        if type(i) is not int or not 0 <= i < len(CLEAN_TOPICS) or i in seen:
            raise ValueError("Invalid batch index")
        seen.add(i)
        f = cache / f"{i:03}.json"
        job = f.with_suffix(".request.json")
        if sha256(f) != batch["sha256"]:
            raise ValueError("Unreviewed cleaning batch")
        row = json.loads(f.read_text())
        if (
            row["index"] != i
            or row["topic"] != CLEAN_TOPICS[i]
            or row["done_reason"] != "stop"
            or (row["model"], row["digest"]) != teacher
            or sha256(job) != row["request_sha256"]
            or json.loads(job.read_text()) != cleaning(i)
        ):
            raise ValueError("Changed cleaning request or teacher")
        op = CLEAN_OPS[i] if i < len(CLEAN_OPS) else POLICY
        required = (
            [] if op == POLICY else ["FIRST", "SECOND"] if op in PAIR_IDS else ["FIELD"]
        )
        queries = json.loads(row["response"])["queries"]
        for j in batch["slots"]:
            if type(j) is not int or not 0 <= j < len(queries):
                raise ValueError("Invalid query index")
            q = queries[j].strip()
            if (
                not re.fullmatch(r"[a-zA-Z][A-Za-z0-9 ,.'?-]{5,115}", q)
                or re.findall(r"\b(?:FIELD|FIRST|SECOND)\b", q) != required
                or bool(re.search(r"\bnulls?\b", q, re.I)) != (op == POLICY)
            ):
                raise ValueError(f"Unexpected wording at {i}:{j}")
            pools[op].add(q if q.endswith((".", "?")) else q + ".")
    if any(len(terms) < 2 for terms in pools.values()):
        raise ValueError("Need two approved alternatives per task")
    rng = random.Random(SEED + 72)
    result = {}
    for op, terms in pools.items():
        terms = sorted(terms)
        rng.shuffle(terms)
        cut = max(1, len(terms) // 5)
        result[op] = terms[:cut] if split == "validation" else terms[cut:]
    return result


def operations(axis, valid):
    if axis == "policy":
        return [
            (op, op + NULL_OFFSET)
            for i, op in enumerate(sorted(SINGLE))
            if (i % 5 == 4) == valid
        ]
    if axis == "columns":
        return [
            (a, b)
            for a, b in itertools.product(SINGLE, PAIR_IDS)
            if ((a + b) % 5 == 0) == valid
        ]
    if axis == "pair":
        return contrasts(PAIR_IDS, valid)
    offset = NULL_OFFSET if axis == "workflow" else 0
    return [(a + offset, b + offset) for a, b in contrasts(SINGLE, valid)]


def kind(axis, op):
    if axis == "function":
        return axis
    if op >= NULL_OFFSET:
        return "workflow"
    return "pair" if op in PAIR_IDS else "basic"


def clause(op, words, style, rng):
    if style == 0:
        return rng.choice(words[op])
    if op in PAIR_IDS:
        metric = rng.choice(PAIR_TEXT[op - 19])
    else:
        metric = "the " + rng.choice((*SINGLE[op][0], WORDING[op])) + " of FIELD"
    return (
        rng.choice(("Return ", "Find ", "Calculate ", "Print ", "Compute "))
        + metric
        + "."
    )


def render(first, second, task, note, style):
    task = (
        task.replace("FIELD", f"`{first}`")
        .replace("FIRST", f"`{first}`")
        .replace("SECOND", f"`{second}`")
    )
    phrase = " ".join(filter(None, (note, task) if style % 2 == 0 else (task, note)))
    return (
        f"Read JSON records on stdin. {phrase} Print one JSON value.",
        f"{phrase} Input is a JSON array of records on stdin. Output JSON.",
        f"Write a Python script. {phrase} Read a JSON list from standard input; print JSON.",
        f"Process a nonempty JSON array on stdin. {phrase} Send the JSON result to stdout.",
        f"In Python read records as JSON from stdin. {phrase} Output a JSON value.",
        f"Given JSON rows on standard input, {phrase} Return the result via JSON on stdout.",
        f"Python: accept a JSON list of rows on stdin. {phrase} Print the answer as JSON.",
        f"Read a JSON array from stdin and produce one JSON result. {phrase}",
    )[style]


def grid(axis, mode, ops, keys, fixed, swap, terms, valid, rng):
    style = rng.randrange(6, 8) if valid else rng.randrange(6)
    variant = rng.randrange(4)
    quote = rng.random() < 0.5
    note = rng.choice(terms[POLICY])
    if axis == "function":
        prompts = {}
    else:
        use_local = rng.random() < 0.32
        prompts = {
            op: clause(op, terms, use_local, rng)
            for op in dict.fromkeys(x % NULL_OFFSET for x in ops)
        }
    for name, op in itertools.product(keys, ops):
        skill = kind(axis, op)
        task = op % NULL_OFFSET
        a, b = (fixed, name) if swap else (name, fixed)
        row = dict(skill=skill, name=name, fixed=fixed, operation=op, axis=axis)
        if axis == "function":
            row["request"] = dict(mode=MODES[mode])
            question = wording(row, 6 if valid else style, variant, quote, 0)
            if quote and mode == 0:
                row["answer_cuts"] = [4]
        else:
            question = render(
                a, b, prompts[task], note if skill == "workflow" else "", style
            )
        request, answer, checks = program(skill, mode, task, a, b, question)
        yield dict(row, phrase=question, request=request, answer=answer), checks


def build(vocabulary, cache, review, output, tok, rounds=56, validation_rounds=4):
    if min(rounds, validation_rounds) < 1:
        raise ValueError("Expected nonempty splits")
    spec = json.loads(review.read_text())
    pools, teacher, sources = collect(vocabulary, set())
    wording_by_split = {
        split: review_batches(cache, spec["batches"], teacher, split)
        for split in ("train", "validation")
    }
    used = {"field1", "field2", "local_input", "local_fixed", *spec["reserved"]}
    total = rounds + validation_rounds
    seed = SEED + 82
    rng = random.Random(seed)
    funcs = names(pools["functions"], used, 4 * total, rng)
    fields = names(pools["fields"], used, 34 * total, rng)
    for i, key in enumerate(fields):
        if i % 3 == 0:
            new = (
                rng.choice(
                    (
                        "gross_",
                        "offsite_",
                        "team_",
                        "logged_",
                        "daily_",
                        "incoming_",
                        "raw_",
                    )
                )
                + key
            )
            if new not in used:
                used.add(new)
                fields[i] = new
    result = dict(
        grounding=1,
        seed=seed,
        tokenizer=tok.fingerprint,
        teacher=teacher,
        review=sha256(review),
        sources=sources,
        splits={},
    )
    output.mkdir(parents=True, exist_ok=False)
    for split, count in (("train", rounds), ("validation", validation_rounds)):
        path = output / (split + ".jsonl")
        valid = split == "validation"
        choices = {}
        for axis in dict.fromkeys(AXES):
            pairs = operations(axis, valid)
            rng.shuffle(pairs)
            choices[axis] = itertools.cycle(pairs)
        checks = grids = 0
        with path.open("x") as stream:
            for i in range(count):
                for j, axis in enumerate(AXES):
                    mode = (i + j) % 3
                    swap = False
                    fixed = None
                    if axis == "function":
                        swap = mode != 0
                        fixed = (funcs if swap else fields).pop()
                    if axis in ("pair", "columns"):
                        fixed = fields.pop()
                        swap = axis == "pair" and i % 2 == 0
                    pool = funcs if axis == "function" and not swap else fields
                    keys = (pool.pop(), pool.pop())
                    for row, n in grid(
                        axis,
                        mode,
                        next(choices[axis]),
                        keys,
                        fixed,
                        swap,
                        wording_by_split[split],
                        valid,
                        rng,
                    ):
                        print(
                            json.dumps(dict(row, grid=f"{split}-{grids}")), file=stream
                        )
                        checks += n
                    grids += 1
        result["splits"][split] = dict(
            examples=4 * grids, grids=grids, checks=checks, sha256=sha256(path)
        )
    if funcs or fields:
        raise ValueError("Unused names")
    write_json(output / "source.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("vocabulary", "cache", "review", "output", "tokenizer"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    report = build(
        args.vocabulary,
        args.cache,
        args.review,
        args.output,
        HFTokenizer(args.tokenizer),
    )
    print(report["splits"])
