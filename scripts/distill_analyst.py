#!/usr/bin/env python3
"""Small paired sequence-distillation experiment on public analyst tasks.

Selection reads the training split only. Teacher requests contain problem
statements and a shared I/O contract, never validation inputs or solutions.
No model output is executed by this module.
"""

import argparse
import ast
import hashlib
import json
import os
import random
import sqlite3
import sys
import urllib.request
from collections import Counter
from contextlib import closing
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.download_python_data import sha256
from scripts.prepare_analyst import equal
from scripts.prepare_business import (
    FILE,
    SHA256,
    expected,
    fixtures,
    parse_query,
    script,
)
from scripts.prepare_expansion import instruction_key, shape

SEED = 20261222
BATCH = 6
LIMIT = 48
MODEL = "deepseek-flash"
OUTPUT_TOKENS = 2304
END = "print(json.dumps(result, allow_nan=False))\n"
START = "rows = json.load(sys.stdin)\n"
DOMAINS = {
    "hospitality",
    "hospitality technology",
    "education",
    "public transportation",
    "real estate",
    "media",
    "energy",
    "sustainable energy",
    "construction",
    "human resources",
    "automotive",
    "music",
    "sports entertainment",
    "telecommunications",
    "arts operations and management",
    "music industry",
    "government services",
    "fashion",
    "retail",
    "startups",
    "water resources",
    "waste management",
}


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def select(training):
    choices = []
    with training.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if (
                row["origin"] == "gretel"
                and row["operation"] == "aggregate"
                and row["domain"] in DOMAINS
                and len(row["prompt"]) <= 310
                and " times " not in row["prompt"]
            ):
                choices.append(row)
    random.Random(SEED).shuffle(choices)
    groups = Counter()
    result = []
    for row in choices:
        op = row["prompt"].split("Report the ")[1].split(" of ")[0]
        group = "groups = {}" in row["code"]
        category = (op, group)
        if groups[category] >= (6 if op in ("count", "sum", "arithmetic mean") else 3):
            continue
        groups[category] += 1
        head, body = row["code"].split(START)
        result.append(
            dict(
                id=row["id"],
                prompt=row["prompt"],
                header=head + START,
                control=body.removesuffix(END),
            )
        )
    if len(result) != LIMIT or len({r["id"] for r in result}) != LIMIT:
        raise ValueError(
            "Need 48 distinct training examples across ten aggregation categories"
        )
    return result


def queries(source_dir, rows):
    import pyarrow.parquet as pq

    path = source_dir / FILE
    if sha256(path) != SHA256:
        raise ValueError("Unexpected source data")
    needed = {r["id"]: r for r in rows}
    if len(needed) != len(rows):
        raise ValueError("Repeated source ID")
    found = {}
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=1024, columns=["id", "sql"], use_threads=False
    ):
        for row in batch.to_pylist():
            if row["id"] not in needed:
                continue
            ref = needed[row["id"]]
            query = parse_query(row["sql"])
            if not query or script(query) != (
                ref["prompt"],
                ref["header"] + ref["control"] + END,
            ):
                raise ValueError("Mismatched control task")
            found[row["id"]] = query
    if needed.keys() != found.keys():
        raise ValueError("Missing training queries")
    return found


def request_data(batch):
    system = (
        'Solve each Python problem independently. Return JSON only: {"solutions":[{"id":integer,"body":string}, ...]}. '
        "Write complete, concise idiomatic Python 3.10 statements for ONLY the gap between the supplied header and the final print(json.dumps(result, allow_nan=False)). "
        "Each header already loads rows, a list of dicts, and sets up all imports. Assign result. No other input, output or imports. "
        "Use simple loops, comprehensions, dicts and built-ins. Never use files, modules, comments, function definitions, markdown, or external calls. "
        "Prefer short clear solutions. Honor exact field names, null for empty cases when specified, and all conditions.\n"
    )
    public = [{k: r[k] for k in ("id", "prompt", "header")} for r in batch]
    messages = [
        dict(role="system", content=system),
        dict(role="user", content=json.dumps(public)),
    ]
    body = dict(
        model=MODEL,
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0,
        thinking={"type": "disabled"},
        max_tokens=OUTPUT_TOKENS,
    )
    if len(batch) > BATCH or len(json.dumps(body).encode()) > 5600:
        raise ValueError("Teacher input exceeds the pilot budget")
    return body


def generate(work):
    selection = json.loads((work / "selection.json").read_text())
    rows = selection["rows"]
    if len(rows) != LIMIT:
        raise ValueError("Wrong pilot size")
    out = work / "teacher"
    out.mkdir(exist_ok=True)
    for offset in range(0, LIMIT, BATCH):
        body = request_data(rows[offset : offset + BATCH])
        cached_response(out / f"{offset // BATCH:02}.json", body)


def cached_response(path, body):
    payload = json.dumps(body).encode()
    digest = hashlib.sha256(payload).hexdigest()
    if path.exists():
        if json.loads(path.read_text())["request_sha256"] != digest:
            raise ValueError("The prompt changed; refusing to reuse a response")
        return
    # Record intent before sending: a timeout must not create duplicate charges.
    write_json(path.with_suffix(".request"), body)
    req = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["DEEPSEEK_API_TOKEN"],
        },
    )
    with urllib.request.urlopen(req, timeout=120) as stream:
        response = json.load(stream)
    choice = response["choices"][0]
    record = dict(
        request_sha256=digest,
        model=response["model"],
        usage=response["usage"],
        finish=choice["finish_reason"],
        content=choice["message"]["content"],
    )
    write_json(path, record)
    print(
        path.name,
        record["model"],
        record["finish"],
        record["usage"]["prompt_tokens"],
        record["usage"]["completion_tokens"],
        flush=True,
    )


def answers(work, rows):
    items = {}
    for offset in range(0, len(rows), BATCH):
        batch = rows[offset : offset + BATCH]
        path = work / "teacher" / f"{offset // BATCH:02}.json"
        response = json.loads(path.read_text())
        request_hash = hashlib.sha256(
            json.dumps(request_data(batch)).encode()
        ).hexdigest()
        if response["request_sha256"] != request_hash or response["finish"] != "stop":
            raise ValueError(f"Incomplete or stale teacher response: {path}")
        solutions = json.loads(response["content"])["solutions"]
        if sorted(x["id"] for x in solutions) != sorted(r["id"] for r in batch):
            raise ValueError(f"Mismatched teacher IDs: {path}")
        for solution in solutions:
            body = solution["body"]
            if not isinstance(body, str) or len(body) > 1200 or "<|" in body:
                raise ValueError("Invalid solution")
            items[solution["id"]] = body.rstrip() + "\n"
    return items


def cases(query):
    inputs = list(fixtures(query))
    mixed = inputs[2]
    inputs.extend(
        [
            mixed[::-1],
            mixed * 2,
            [mixed[0], mixed[-1], mixed[-1]],
            [mixed[0], mixed[1], mixed[4], mixed[5]],
        ]
    )
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE observations(g,x,y,f0,f1)")
        return [dict(input=data, expected=expected(db, query, data)) for data in inputs]


def holdout(path):
    counts = Counter()
    held = []
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["origin"] != "gretel" or row["operation"] != "aggregate":
                continue
            grouped = "groups = {}" in row["code"]
            if counts[grouped] >= 4:
                continue
            counts[grouped] += 1
            header, body = row["code"].split(START)
            held.append(
                dict(row, header=header + START, control=body.removesuffix(END))
            )
    if len(held) != 8:
        raise ValueError("Need four grouped and four scalar validation tasks")
    return sorted(held, key=lambda r: "groups = {}" not in r["code"])


def make_quiz(held, source):
    keys = []
    questions = []
    for row in held:
        name = f"gretel-{row['id']}"
        prefix = "# " + row["prompt"] + "\n" + row["header"]
        keys.append(
            dict(
                name=name,
                prompt=row["prompt"],
                prefix=prefix,
                middle=row["control"],
                suffix=END,
                cases=cases(source[row["id"]])[:4],
            )
        )
        for request in [
            dict(mode="prompt", prompt=row["prompt"], max_new_tokens=180),
            dict(mode="prefix", prefix=prefix, max_new_tokens=140),
            dict(mode="infill", prefix=prefix, suffix=END, max_new_tokens=130),
        ]:
            questions.append(dict(name=name, request=request))
    return keys, questions


def review_batch(rows, teacher, source, keys):
    prompts = {instruction_key(q["prompt"]) for q in keys}
    templates = {
        shape(ast.parse(q["prefix"] + q["middle"] + q["suffix"])) for q in keys
    }
    for row in rows:
        if instruction_key(row["prompt"]) in prompts:
            raise ValueError("Held-out instruction in training")
        tests = cases(source[row["id"]])
        programs = {}
        for arm, body in [("control", row["control"]), ("teacher", teacher[row["id"]])]:
            program = row["header"] + body + END
            if shape(ast.parse(program)) in templates:
                raise ValueError("Held-out template in training")
            programs[arm] = program
        yield dict(id=row["id"], programs=programs, inputs=[c["input"] for c in tests])


def verified_pairs(rows, teacher, source, review, observations):
    # Match an external, isolated runner's observed JSON by program digest.
    # Never run teacher code in the builder, even if it passes a syntax test.
    for row, case in zip(rows, review, strict=True):
        expected_rows = cases(source[row["id"]])
        for program in case["programs"].values():
            digest = hashlib.sha256(program.encode()).hexdigest()
            outputs = observations.get(digest)
            if (
                not isinstance(outputs, list)
                or len(outputs) != len(expected_rows)
                or not all(
                    equal(output, test["expected"])
                    for output, test in zip(outputs, expected_rows, strict=True)
                )
            ):
                break
        else:
            yield dict(row, teacher=teacher[row["id"]], cases=len(expected_rows))


def prepare(args):
    work = args.work
    rows = json.loads((work / "selection.json").read_text())["rows"]
    teacher = answers(work, rows)
    held = holdout(args.validation)
    source = queries(args.source_dir, rows + held)
    keys, questions = make_quiz(held, source)
    primary = {"deepseek": args.questions, "business": args.challenge}
    reserved = list(keys)
    for path in primary.values():
        reserved.extend(json.loads(path.with_name("key.json").read_text()))
    review = list(review_batch(rows, teacher, source, reserved))
    if args.action == "review":
        write_json(work / "review.json", review)
        return
    if json.loads((work / "review.json").read_text()) != review:
        raise ValueError("Changed inputs after review")
    observed = json.loads(args.observations.read_text())
    pairs = list(verified_pairs(rows, teacher, source, review, observed))
    if not pairs:
        raise ValueError("No verified pairs")
    near = work / "near"
    near.mkdir()
    write_json(near / "key.json", keys)
    write_json(near / "questions.json", questions)
    write_json(work / "pairs.json", pairs)
    quizzes = {**primary, "near": near / "questions.json"}
    write_json(
        work / "plan.json",
        dict(
            parent_sha256=sha256(args.parent),
            selection=sha256(work / "selection.json"),
            pairs=sha256(work / "pairs.json"),
            quiz_hashes={name: sha256(path) for name, path in quizzes.items()},
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["select", "generate", "review", "verify"])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--training", type=Path)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--challenge", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--observations", type=Path)
    args = parser.parse_args()
    if args.action in ("review", "verify"):
        if not (args.validation and args.questions and args.challenge):
            parser.error("Specify --validation, --questions and --challenge")
        if args.action == "verify" and not (args.observations and args.parent):
            parser.error("Verification requires --observations and --parent")
        prepare(args)
        return
    if args.action == "generate":
        if not os.environ.get("DEEPSEEK_API_TOKEN"):
            parser.error("Set DEEPSEEK_API_TOKEN in the environment")
        queries(
            args.source_dir,
            json.loads((args.work / "selection.json").read_text())["rows"],
        )
        generate(args.work)
    else:
        if not args.training:
            parser.error("Selection requires --training")
        rows = select(args.training)
        queries(args.source_dir, rows)
        args.work.mkdir(parents=True, exist_ok=True)
        write_json(
            args.work / "selection.json",
            dict(training_sha256=sha256(args.training), seed=SEED, rows=rows),
        )


if __name__ == "__main__":
    main()
