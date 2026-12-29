#!/usr/bin/env python3
"""Short stdlib scripts for learning to finish a program from inside its body."""

import argparse
import ast
import json
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.tokenizer_hf import HFTokenizer
from scripts.analytics_tasks import Example
from scripts.curate_python import manifest
from scripts.distill_analyst import END, START, write_json
from scripts.download_python_data import sha256
from scripts.prepare_analyst import TRAIN, VALID, verify
from scripts.prepare_expansion import Screen, instruction_key, shape

SEED = 7319
INPUTS = ([7, 2, 0, -3, 7], [0], [-9, -2, -2, -3], [0.5, 3, 1.25, 0])


def metrics():
    # Each reference computes the expected value independently of the source.
    yield ("total", "sum", "combined value"), "sum({v})", math.fsum
    yield (
        ("maximum", "largest value", "highest reading"),
        "max({v})",
        lambda a: sorted(a)[-1],
    )
    yield (
        ("minimum", "lowest reading", "smallest value"),
        "min({v})",
        lambda a: sorted(a)[0],
    )
    yield (
        ("mean", "arithmetic average", "average"),
        "sum({v}) / len({v})",
        statistics.mean,
    )
    yield (
        ("number of observations", "count of entries", "length of the list"),
        "len({v})",
        lambda a: sum(1 for _ in a),
    )
    yield (
        ("distinct count", "number of unique values", "count of distinct readings"),
        "len(set({v}))",
        lambda a: len(dict.fromkeys(a)),
    )
    yield (
        ("range", "difference between maximum and minimum", "largest minus smallest"),
        "max({v}) - min({v})",
        lambda a: sorted(a)[-1] - sorted(a)[0],
    )
    yield (
        (
            "net change from first to last",
            "last minus first",
            "change between the last and first readings",
        ),
        "{v}[-1] - {v}[0]",
        lambda a: sum(y - x for x, y in zip(a, a[1:], strict=False)),
    )
    yield (
        ("zero count", "number of zero values", "count of entries equal to zero"),
        "{v}.count(0)",
        lambda a: len([x for x in a if x == 0]),
    )
    yield (
        (
            "count of negative values",
            "number of entries below zero",
            "number of negative readings",
        ),
        "sum(x < 0 for x in {v})",
        lambda a: len([x for x in a if x < 0]),
    )
    yield (
        (
            "count of positive values",
            "number of entries above zero",
            "number of positive readings",
        ),
        "sum(x > 0 for x in {v})",
        lambda a: len([x for x in a if x > 0]),
    )
    yield (
        (
            "total of positive values",
            "sum of numbers above zero",
            "sum ignoring negatives",
        ),
        "sum(x for x in {v} if x > 0)",
        lambda a: sum(max(0, x) for x in a),
    )
    yield (
        ("total absolute value", "sum of absolute values", "sum of magnitudes"),
        "sum(abs(x) for x in {v})",
        lambda a: sum(x if x >= 0 else -x for x in a),
    )
    yield (
        (
            "values in ascending order",
            "list sorted from low to high",
            "sorted list, smallest first",
        ),
        "sorted({v})",
        lambda a: sorted(a, reverse=True)[::-1],
    )
    yield (
        (
            "values in descending order",
            "list sorted from high to low",
            "sorted list, largest first",
        ),
        "sorted({v}, reverse=True)",
        lambda a: sorted(a)[::-1],
    )
    yield (
        (
            "list without duplicates in first-seen order",
            "unique values in original order",
            "list keeping only the first copy of each value",
        ),
        "list(dict.fromkeys({v}))",
        lambda a: sorted(set(a), key=a.index),
    )


def series(schemas, rng):
    for domain, _, _, first, second in schemas:
        for field in (first, second):
            for names, recipe, reference in metrics():
                question = rng.choice(names)
                data = f"a nonempty JSON {rng.choice(['array', 'list'])} of {field} numbers for {domain}"
                prompt = rng.choice(
                    (
                        f"Read {data} from stdin. Print the {question} as JSON.",
                        f"Calculate the {question} for {data} on standard input. Output JSON using standard Python.",
                        f"I need the {question}. Stdin contains {data}. Write a Python script that prints the result as JSON.",
                        f"Using only the standard library, load {data} from stdin and print the {question} as JSON.",
                    )
                )
                comment = "# " + prompt + "\n"
                variable = rng.choice(
                    ("data", "nums", "values", "numbers", "items", "xs", field)
                )
                expression = recipe.format(v=variable)
                setup = f"import json\n{variable} = json.loads(input())\n"
                left, right = rng.choice(
                    [
                        ("print(json.dumps(", "))\n"),
                        ("result = ", "\nprint(json.dumps(result))\n"),
                    ]
                )
                before = setup + left
                edited = before + expression + right
                program = (
                    "import json\nimport sys\n\nvalues = json.load(sys.stdin)\nresult = "
                    + recipe.format(v="values")
                    + "\nprint(json.dumps(result))\n"
                )
                for source in (program, edited):
                    for inputs in INPUTS:
                        verify(
                            Example("series", prompt, source, reference(inputs)),
                            json.dumps(inputs),
                        )
                middle, after = expression, right
                if (
                    "(" in expression
                    and rng.random() < 0.55
                    and expression.split("(")[0].isidentifier()
                ):
                    middle = expression.split("(")[0]
                    after = expression[len(middle) :] + right
                cut = rng.choice((len(setup), len(before), len(before)))
                yield (
                    prompt,
                    program,
                    comment + edited[:cut],
                    edited[cut:],
                    comment + before,
                    middle,
                    after,
                )


def business(path, rng):
    # Only reuse the previously checked scripts. Never execute loaded data.
    with path.open(encoding="utf-8") as f:
        rows = [
            r
            for r in map(json.loads, f)
            if r["origin"] == "gretel"
            and r["operation"] == "aggregate"
            and r["checks"] >= 3
        ]
    rng.shuffle(rows)
    for row in rows:
        prompt, code = row["prompt"], row["code"]
        before, body = code.split(START)
        before = "# " + prompt + "\n" + before + START
        if not body.endswith(END):
            raise ValueError("Unexpected business script")
        yield prompt, code, before, body, before, body.removesuffix(END), END


def requests(sample):
    prompt, program, prefix, completion, before, middle, after = sample
    return [
        (dict(mode="prompt", prompt=prompt), program),
        (dict(mode="prefix", prefix=prefix), completion),
        (dict(mode="infill", prefix=before, suffix=after), middle),
    ]


def build(expansion, output, tok, exclude):
    info = manifest(expansion, tok, ["analytics"])
    screen = Screen()
    for key in exclude:
        screen.reserve(key)
    rng = random.Random(SEED)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        seed=SEED,
        tokenizer=tok.fingerprint,
        expansion=sha256(expansion / "source.json"),
        gretel=info["sources"]["gretel"]["revision"],
        excluded=screen.excluded,
        splits={},
    )
    for split, schemas, limit in [("train", TRAIN, 144), ("validation", VALID, 16)]:
        counts = Counter()
        path = output / (split + ".jsonl")
        with path.open("x", encoding="utf-8") as out:
            for source, samples in [
                ("series", series(schemas, rng)),
                ("gretel", business(expansion / "analytics" / path.name, rng)),
            ]:
                for sample in samples:
                    if source == "gretel" and counts[source] >= limit:
                        break
                    key = instruction_key(sample[0])
                    items = requests(sample)
                    if key in screen.prompts or any(
                        shape(
                            ast.parse(
                                req.get("prefix", "") + answer + req.get("suffix", "")
                            )
                        )
                        in screen.shapes
                        for req, answer in items
                    ):
                        counts["excluded"] += 1
                        continue
                    screen.prompts.add(key)
                    for req, answer in items:
                        print(
                            json.dumps(dict(source=source, request=req, answer=answer)),
                            file=out,
                        )
                    counts[source] += 1
        if not counts["series"] or not counts["gretel"]:
            raise ValueError("Not enough practice data")
        report["splits"][split] = dict(tasks=counts, sha256=sha256(path))
    write_json(output / "source.json", report)
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expansion", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument(
        "--exclude", type=Path, nargs="+", required=True, help="Reserved quiz keys"
    )
    args = parser.parse_args()
    build(args.expansion, args.output, HFTokenizer(str(args.tokenizer)), args.exclude)


if __name__ == "__main__":
    main()
