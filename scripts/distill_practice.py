#!/usr/bin/env python3
"""Distill analyst requests and expression completions for a local Python student.

Only the generate subcommand makes paid calls. Only synthetic schema contracts
are sent. The teacher never gets references, prior answers or evaluation data.
"""

import argparse
import ast
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.distill_analyst import cached_response, write_json
from scripts.download_python_data import sha256
from scripts.prepare_analyst import TRAIN
from scripts.prepare_expansion import Screen, instruction_key, shape
from scripts.prepare_practice import SEED, metrics, requests

MODEL = "deepseek-v4-pro"
BATCH = 8
MAX_BATCHES = 160
MAX_OUTPUT = 2048
MAX_BYTES = 6000
# Reserve the uncached peak tariff, in millionths of a cent per token.
# One input token per request byte plus explicit headroom for chat framing.
RESERVE = (MAX_BYTES + 1024) * 132 + MAX_OUTPUT * 396


def tasks():
    rows = []
    for domain, k1, k2, v1, v2 in TRAIN:
        for field, key in [(v1, k1), (v2, k2)]:
            for labels, recipe, _ in metrics():
                rows.append(
                    (
                        domain,
                        f"nonempty array of {field} measurements (numbers)",
                        labels[0],
                        recipe.format(v="values"),
                    )
                )
            numbers = "nonempty array of " + field + " measurements (numbers)"
            rows.extend(
                [
                    (
                        domain,
                        numbers,
                        "sum of values below zero",
                        "sum(x for x in values if x < 0)",
                    ),
                    (
                        domain,
                        numbers,
                        "largest three values in descending order, keeping ties, fewer if necessary",
                        "sorted(values, reverse=True)[:3]",
                    ),
                    (
                        domain,
                        numbers,
                        "number of values at least 10",
                        "sum(x >= 10 for x in values)",
                    ),
                    (
                        domain,
                        numbers,
                        "all strictly positive values in original order",
                        "[x for x in values if x > 0]",
                    ),
                    (
                        domain,
                        numbers,
                        "list of consecutive changes, later minus earlier, in time order",
                        "[b - a for a, b in zip(values, values[1:])]",
                    ),
                    (
                        domain,
                        numbers,
                        "position of the first largest value, counting from one",
                        "values.index(max(values)) + 1",
                    ),
                    (
                        domain,
                        "array of numbers or null for " + field,
                        "number of missing entries",
                        "sum(x is None for x in values)",
                    ),
                    (
                        domain,
                        "array of numbers or null for " + field,
                        "sum ignoring missing entries, zero if no numbers",
                        "sum(x for x in values if x is not None)",
                    ),
                ]
            )
            records = f"nonempty array of objects with string {key} and numeric {field}, always present"
            column = f"row[{field!r}]"
            label = f"row[{key!r}]"
            rows.extend(
                [
                    (
                        domain,
                        records,
                        f"total {field}",
                        f"sum({column} for row in values)",
                    ),
                    (
                        domain,
                        records,
                        f"maximum {field}",
                        f"max({column} for row in values)",
                    ),
                    (
                        domain,
                        records,
                        f"minimum {field}",
                        f"min({column} for row in values)",
                    ),
                    (
                        domain,
                        records,
                        f"arithmetic mean of {field}",
                        f"sum({column} for row in values) / len(values)",
                    ),
                    (
                        domain,
                        records,
                        f"number of unique {key} values",
                        f"len({{{label} for row in values}})",
                    ),
                    (
                        domain,
                        records,
                        f"count of records with {field} greater than 10",
                        f"sum({column} > 10 for row in values)",
                    ),
                    (
                        domain,
                        records,
                        f"count of records with negative {field}",
                        f"sum({column} < 0 for row in values)",
                    ),
                    (
                        domain,
                        records,
                        f"list of unique {key} values in ascending order",
                        f"sorted({{{label} for row in values}})",
                    ),
                ]
            )
    random.Random(SEED).shuffle(rows)
    return rows


def request(rows, offset):
    public = [
        dict(id=i, domain=d, schema=s, metric=m)
        for i, (d, s, m, _) in enumerate(rows[offset : offset + BATCH], offset)
    ]
    system = (
        "Create synthetic Python training tasks for data analysts. Return JSON only: "
        '{"solutions":[{"id":integer,"question":string,"expression":string}]}. '
        "For each contract write one natural, concise business question in English (one sentence, 8 to 24 words), preserving EXACTLY the requested metric, field names and conditions. "
        "Use varied wording like a real analyst; no I/O instructions, code, or markdown in the question. The schema and Python I/O instructions will be appended separately. "
        "Solve it independently: expression is a single valid Python 3.10 expression that gives the JSON-serializable answer. "
        "The decoded JSON input is named values. Use only builtins. No imports, assignments, lambdas, function definitions, I/O or external access. "
        "Prefer compact idiomatic expressions. Use x in numeric comprehensions, row for records, a and b for adjacent pairs. Use sum of booleans for conditional counts, set comprehensions for distinct record fields, and sum divided by len for averages. "
        "List operations preserve order unless sorting requested. Return exactly one result per id."
    )
    body = dict(
        model=MODEL,
        temperature=0.4,
        thinking={"type": "disabled"},
        max_tokens=MAX_OUTPUT,
        response_format={"type": "json_object"},
        messages=[
            dict(role="system", content=system),
            dict(role="user", content=json.dumps(public)),
        ],
    )
    if len(public) != BATCH or len(json.dumps(body).encode()) > MAX_BYTES:
        raise ValueError("Invalid size for a paid request")
    return body


def batches(work, count):
    rows = tasks()
    if not 1 <= count <= MAX_BATCHES or count * BATCH > len(rows):
        raise ValueError("Invalid batch count")
    for i in range(count):
        yield work / f"{i:03}.json", request(rows, i * BATCH)


def generate(work, count, cents):
    if not 1 <= cents <= 5000 or count * RESERVE > cents * 1_000_000:
        raise ValueError("Peak cost reservation exceeds budget")
    work.mkdir(parents=True, exist_ok=True)
    for path, body in batches(work, count):
        if (work / "STOP").exists():
            raise InterruptedError("Stopped between requests")
        cached_response(path, body)


def variants(expected):
    # Generate alternatives from local code, never by relaxing comparisons
    # on untrusted syntax. Count only boolean predicates, never numeric sums.
    tree = ast.parse(expected, mode="eval").body
    yield expected
    if (
        isinstance(tree, ast.Call)
        and isinstance(tree.func, ast.Name)
        and tree.func.id == "sum"
    ):
        generator = tree.args[0]
        if isinstance(generator, ast.GeneratorExp) and isinstance(
            generator.elt, ast.Compare
        ):
            target = generator.generators[0].target.id
            yield f"sum(1 for {target} in values if {ast.unparse(generator.elt)})"
    if expected == "values.count(0)":
        yield "sum(x == 0 for x in values)"
        yield "sum(1 for x in values if x == 0)"


def approved(expression, expected):
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return None
    # Compare identifiers, literals, conditions, calls and keywords. Never run
    # generated code, even after a match. Retain the teacher's formulation.
    for reference in variants(expected):
        for version in (
            reference,
            reference.replace("row[", "x[").replace("for row in", "for x in"),
        ):
            if ast.dump(tree) == ast.dump(ast.parse(version, mode="eval")):
                return ast.unparse(tree)
    return None


def accepted(work, count):
    rows = tasks()
    for index, (path, body) in enumerate(batches(work, count)):
        r = json.loads(path.read_text())
        if (
            r["model"] != MODEL
            or r["request_sha256"]
            != hashlib.sha256(json.dumps(body).encode()).hexdigest()
        ):
            raise ValueError("Changed teacher response metadata")
        if r["finish"] != "stop":
            continue
        answers = json.loads(r["content"])["solutions"]
        if sorted(x["id"] for x in answers) != list(
            range(index * BATCH, (index + 1) * BATCH)
        ):
            raise ValueError("Invalid teacher IDs")
        for item in answers:
            _, schema, _, expected = rows[item["id"]]
            question = item["question"].strip()
            expression = item["expression"].strip()
            if (
                not 16 <= len(question) <= 240
                or not question.isprintable()
                or "<|" in question
                or len(expression) > 200
                or not expression.isprintable()
            ):
                continue
            checked = approved(expression, expected)
            if checked is not None:
                yield item["id"], schema, question, checked


def editor_sample(schema, question, expression, rng):
    if "values.index(" in expression:
        question += " Count positions from one."
    if "null" in schema and "sum(x for x" in expression:
        question += " Skip nulls and use zero if no numbers remain."
    contract = f"Read a JSON {schema} from stdin."
    prompt = rng.choice(
        (
            f"{question} {contract} Print JSON using the Python standard library.",
            f"{contract} {question} Print the answer as JSON.",
            f"Write a Python script. {contract} Print one JSON value. {question}",
        )
    )
    program = (
        "import json\nimport sys\n\nvalues = json.load(sys.stdin)\nresult = "
        + expression
        + "\nprint(json.dumps(result))\n"
    )
    name = rng.choice(("data", "values", "items", "nums", "numbers", "xs", "rows"))
    # Substitute a variable, never a field name inside a string literal.
    tree = ast.parse(expression, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "values":
            node.id = name
    text = ast.unparse(tree)
    base = f"# {prompt}\nimport json\n{name} = json.loads(input())\n"
    left, right = rng.choice(
        [("print(json.dumps(", "))\n"), ("result = ", "\nprint(json.dumps(result))\n")]
    )
    before = base + left
    cut = rng.choice((len(base), len(before), len(before)))
    end = text.find("(")
    if end < 1 or not text[:end].isidentifier() or rng.random() < 0.6:
        end = len(text)
    return (
        prompt,
        program,
        before[:cut],
        before[cut:] + text + right,
        before,
        text[:end],
        text[end:] + right,
    )


def build(work, count, practice, output, exclude):
    # Retain the initial frozen quiz exclusions and hold two domains aside
    # for choosing the epoch. The test questions are not validation data.
    screen = Screen()
    for key in exclude:
        screen.reserve(key)
    original = json.loads((practice / "source.json").read_text())
    if not set(original["excluded"].values()) <= set(screen.excluded.values()):
        raise ValueError("Missing original quiz exclusions")
    rng = random.Random(SEED)
    rows = tasks()
    reserved = {schema[0] for schema in TRAIN[-2:]}
    splits = {"train": [], "validation": []}
    counts = Counter()
    for index, schema, question, expression in accepted(work, count):
        sample = editor_sample(schema, question, expression, rng)
        items = requests(sample)
        if instruction_key(sample[0]) in screen.prompts or any(
            shape(ast.parse(req.get("prefix", "") + answer + req.get("suffix", "")))
            in screen.shapes
            for req, answer in items
        ):
            counts["excluded"] += 1
            continue
        screen.prompts.add(instruction_key(sample[0]))
        split = "validation" if rows[index][0] in reserved else "train"
        for req, answer in items:
            splits[split].append(
                dict(source=MODEL, id=index, request=req, answer=answer)
            )
        counts[split] += 1
    if not all(splits.values()):
        raise ValueError("Need accepted training and validation samples")
    report = dict(
        tokenizer=original["tokenizer"],
        seed=SEED,
        excluded=screen.excluded,
        counts=counts,
        model=MODEL,
        held_out_domains=sorted(reserved),
        replies={p.name: sha256(p) for p, _ in batches(work, count)},
        splits={},
    )
    output.mkdir(parents=True, exist_ok=False)
    for name, examples in splits.items():
        path = output / (name + ".jsonl")
        with path.open("x", encoding="utf-8") as f:
            for row in examples:
                print(json.dumps(row), file=f)
        report["splits"][name] = dict(sha256=sha256(path), examples=len(examples))
    write_json(output / "source.json", report)
    print(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "audit", "build"))
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--batches", required=True, type=int)
    parser.add_argument("--max-cents", type=int, default=0)
    parser.add_argument("--practice", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--exclude", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "generate":
        generate(args.work, args.batches, args.max_cents)
    elif args.action == "build":
        if not args.practice or not args.output or not args.exclude:
            parser.error("build requires --practice, --output and --exclude")
        build(args.work, args.batches, args.practice, args.output, args.exclude)
    else:
        samples = list(accepted(args.work, args.batches))
        usage = [
            json.loads(path.read_text())["usage"]
            for path, _ in batches(args.work, args.batches)
        ]
        inputs = sum(r["prompt_tokens"] for r in usage)
        outputs = sum(r["completion_tokens"] for r in usage)
        print(
            dict(
                accepted=len(samples),
                requested=args.batches * BATCH,
                prompt=inputs,
                completion=outputs,
                peak_usd=(inputs * 1.32 + outputs * 3.96) / 1e6,
            )
        )


if __name__ == "__main__":
    main()
