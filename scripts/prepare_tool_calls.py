#!/usr/bin/env python3
"""Train a separate read-only tool selection tail from checked analyst requests."""

import argparse
import collections
import itertools
import json
import random
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.tokenizer_hf import HFTokenizer
from scripts.complete_python import bind_columns
from scripts.distill_analyst import write_json
from scripts.distill_common import DOMAINS, MODEL, STYLES, normalized
from scripts.distill_workflows import (
    SIGNED,
    answers,
    apply_budget,
    body,
    charge,
    count,
    reserve,
    response,
    usage,
)
from scripts.download_python_data import sha256
from scripts.prepare_practice import SEED

# The numeric ids refer to the reviewed contracts in distill_common, not keywords.
OPERATIONS = {
    0: "sum",
    1: "mean",
    2: "median",
    3: "min",
    4: "max",
    16: "distinct",
    22: "missing",
    7: "negative",
}
TOOLS = ("describe_dataset", "aggregate_column")
ROUTE = (
    "Choose python, clarify, describe_dataset(), or aggregate_column(column, operation: "
    + ", ".join(OPERATIONS.values())
    + ").\n"
)


def decision(label):
    if label in OPERATIONS.values():
        return dict(
            name="aggregate_column", arguments=dict(column="field1", operation=label)
        )
    if label not in ("python", "clarify", "describe_dataset"):
        raise ValueError("Unsupported tool selection")
    return dict(name=label, arguments={})


def route_input(text):
    bound, fields = bind_columns(dict(mode="prompt", prompt=text))
    return dict(mode="prompt", prompt=ROUTE + bound["prompt"]), fields


# The model can propose a well-formed but wrong calculation. A reader should
# be able to find the proposed metric in the user's words before it runs.
# This check can veto a call, never change the operation or manufacture one.
CUES = {
    "sum": {"sum", "total"},
    "mean": {"mean", "average"},
    "median": {"median"},
    "min": {"min", "minimum", "smallest", "lowest"},
    "max": {"max", "maximum", "largest", "highest"},
    "missing": {"missing", "null", "nulls"},
    "distinct": {"distinct", "unique", "different"},
    "negative": {"negative", "negatives"},
}


def supported(text, action):
    if action["name"] != "aggregate_column":
        return action
    # Do not use a column name (e.g. total_price) as evidence of intent.
    words = set(re.findall("[a-z]+", re.sub(r"`[^`]*`", "", text.lower())))
    labels = {key for key, terms in CUES.items() if terms & words}
    if labels != {action["arguments"]["operation"]} or words & {
        "if",
        "when",
        "where",
        "by",
        "except",
        "excluding",
        "only",
        "filter",
        "filtered",
        "per",
        "not",
        "without",
        "percent",
        "percentage",
        "group",
        "grouped",
        "after",
        "before",
    }:
        return decision("clarify")
    return action


def is_edit(text):
    return (
        re.search(
            r"\b(delete|remove|update|overwrite|edit|email|upload|drop|modify|replace|fill|impute|rename|write|save|insert|append|change|set|clear|export)\b",
            re.sub(r"`[^`]*`", "", text),
            re.I,
        )
        is not None
    )


# Each batch mixes valid calls, unavailable operations, explicit code requests
# and schema lookups. The teacher writes only synthetic questions and the
# corresponding structured actions, never sees the held-out questions.
NEGATIVES = (
    "edit or overwrite the file",
    "apply a row filter before summing",
    "take a percentage",
    "group by a category",
    "ask for several statistics at once",
    "calculate sample standard deviation",
    "impute missing values",
    "plot a chart",
)
CODE = (
    "a Python function to deduplicate strings",
    "Python for transforming a list of dictionaries",
    "a Python script for computing averages",
    "a Python function to split a sequence into chunks",
    "Python for parsing dates",
    "Python to group records",
    "a Python script for data validation",
    "a Python function to clean a text column",
)


def tool_plan(index):
    rng = random.Random(f"{SEED}:choices:{index}")
    rows = []
    for label in [
        *OPERATIONS.values(),
        "describe_dataset",
        "python",
        "clarify",
        "clarify",
    ]:
        topic, category, _, x, y = rng.choice(DOMAINS)
        column = rng.choice([x, y])
        if label == "negative":
            topic, column = rng.choice(SIGNED)
        if label == "distinct":
            column = category
        if label in OPERATIONS.values():
            task = (
                "Ask for the "
                + {
                    "missing": "count of missing entries",
                    "negative": "count of negative entries",
                    "distinct": "count of distinct values",
                }.get(label, label)
                + " of field1, which represents "
                + column
            )
        elif label == "python":
            task = "Ask to write " + rng.choice(CODE)
        elif label == "describe_dataset":
            task = "Ask what columns are available or for the dataset schema"
        else:
            task = "Ask to " + rng.choice(NEGATIVES)
        rows.append((label, topic, task))
    rng.shuffle(rows)
    return rows


def teacher_request(index):
    instruction = (
        "Generate terse but varied English business analyst requests and solve each tool-selection task. Input: [id,domain,task]. "
        'Output JSON {"answers":[[id,"question","name",arguments_object],...]}. Use questions real users would type, 6 to 25 words. '
        "For each single statistic mention exactly the literal column field1 (explain its meaning when useful) and explicitly name the metric or a common synonym. No filters, ratios, time windows or groups unless requested. "
        'Use aggregate_column with {"column":"field1","operation":"sum|mean|median|min|max|distinct|negative|missing"}, choosing one. For negative or missing, ask to count rows, never sum. '
        "Use describe_dataset with {} to list fields. Use python with {} only when explicitly asked for Python code (include Python in prompt). All unsupported requests including charts, edits and filters must use clarify with {}. Do not output code."
    )
    tasks = [[n, topic, task] for n, (_, topic, task) in enumerate(tool_plan(index))]
    if index >= 6:
        # Preserve the six pilot requests for replay. The initial teacher often
        # put the domain in the answer and omitted the actual column token.
        instruction = instruction.replace("[id,domain,task]", "[id,task]") + (
            " Exactly four elements per answer, no domain column, no nested tool name. "
            'For example: [0,"What is the highest payout in field1 for our dealers?","aggregate_column",{"column":"field1","operation":"max"}], '
            '[1,"In the ledger, count negative entries in field1.","aggregate_column",{"column":"field1","operation":"negative"}], '
            '[2,"Replace invalid entries in field1 with zero.","clarify",{}]. '
            "Make each new question specific to its domain, using realistic context. Never rename field1. Never add a subgroup or condition for a simple aggregate."
        )
        tasks = [[n, topic + ": " + task] for n, topic, task in tasks]
    return body(
        MODEL, instruction, dict(style=STYLES[index % len(STYLES)], tasks=tasks), 1100
    )


def teacher_examples(work, stats):
    directory = work / "tools"
    for k in range(count(directory)):
        payload = teacher_request(k)
        path = directory / f"{k:05}.json"
        if not path.exists():
            stats["uncertain"] += len(tool_plan(k))
            stats["reserved_nano_usd"] += reserve(payload)
            continue
        doc = response(path, payload)
        stats["peak_nano_usd"] += charge(doc, payload)
        plan = tool_plan(k)
        batch = answers(doc, len(plan), 4)
        if not batch:
            stats["malformed"] += len(plan)
        for idx, text, name, args in batch:
            target = plan[idx][0]
            if (
                not isinstance(text, str)
                or not 4 <= len(text.split()) <= 48
                or not text.isprintable()
                or "<|" in text
                or "#" in text
                or len(text) > 380
                or dict(name=name, arguments=args) != decision(target)
            ):
                stats["rejected"] += 1
                continue
            text = text.replace(chr(96), "")
            fields = set(re.findall(r"\bfield[0-9]+\b", text))
            text = re.sub(r"\bfield1\b", chr(96) + "field1" + chr(96), text)
            terms = set(re.findall("[a-z]+", text.lower()))
            if target in OPERATIONS.values():
                if (
                    fields != {"field1"}
                    or is_edit(text)
                    or supported(text, decision(target)) != decision(target)
                    or terms & {"python", "script", "code"}
                ):
                    stats["rejected"] += 1
                    continue
                if target in ("negative", "missing", "distinct") and not terms & {
                    "count",
                    "many",
                    "number",
                    "often",
                }:
                    stats["rejected"] += 1
                    continue
            if (
                (target == "python" and "python" not in terms)
                or (
                    target == "describe_dataset"
                    and (fields or not terms & {"schema", "columns", "fields"})
                )
                or (target == "clarify" and "python" in terms)
            ):
                stats["rejected"] += 1
                continue
            stats["accepted"] += 1
            yield text, target


def examples(source):
    path = source / "train.jsonl"
    meta = json.loads((source / "source.json").read_text())
    if sha256(path) != meta["splits"]["train"]["sha256"]:
        raise ValueError("Teacher training split changed")
    rng = random.Random(SEED)
    with path.open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            if not row.get("skill", "").startswith("curated_"):
                continue
            skill = int(row["skill"].split("_")[1])
            req = row["request"]
            prompt = req.get("prompt") or req["prefix"].splitlines()[0].removeprefix(
                "# "
            )
            text, sep, _ = prompt.rpartition(" Read a nonempty JSON array of records")
            if not sep:
                raise ValueError("Unexpected question format")
            if skill in OPERATIONS:
                yield text, OPERATIONS[skill]
            elif skill in (5, 6, 10, 12, 18, 23, 27, 29, 37, 42, 47):
                yield text, "clarify"
            if rng.random() < 0.15:
                yield (
                    rng.choice(
                        [
                            "Write a Python script. " + text,
                            "Give me Python code for this: " + text,
                            prompt,
                            "Implement this in Python: " + text,
                        ]
                    ),
                    "python",
                )
    prefixes = (
        "Show the columns in",
        "Which fields are in",
        "Describe the schema of",
        "List column names for",
        "How many rows and columns are in",
        "What fields can I use in",
        "What is the structure of",
        "Inspect the schema for",
        "Tell me the row count of",
        "Can you list the fields in",
        "What columns are available in",
    )
    for domain, *_ in DOMAINS:
        for prefix in prefixes:
            yield f"{prefix} the {domain} dataset?", "describe_dataset"
        for action in ("Delete", "Modify", "Email", "Overwrite"):
            yield f"{action} the {domain} data.", "clarify"


def build(source, quiz, output, tokenizer, teacher=None, extra_quiz=None):
    tok = HFTokenizer(str(tokenizer))
    tok.check_fingerprint(
        json.loads((source / "source.json").read_text())["tokenizer"], str(source)
    )
    seen = {
        normalized(route_input(r["text"])[0]["prompt"])
        for r in json.loads(quiz.read_text())
    }
    if extra_quiz:
        seen.update(
            normalized(route_input(r["text"])[0]["prompt"])
            for r in json.loads(extra_quiz.read_text())
        )
    stats = collections.Counter()
    groups = collections.defaultdict(list)
    additions = teacher_examples(teacher, stats) if teacher else ()
    labels = {}
    for text, label in itertools.chain(examples(source), additions):
        req, fields = route_input(text)
        key = normalized(req["prompt"])
        if key in seen:
            if teacher:
                stats["excluded"] += 1
            continue
        if teacher and key in labels:
            prev = labels[key]
            if prev and prev[0] != label:
                labels[key] = None
                stats["conflicting"] += 2
            else:
                stats["duplicate"] += 1
            continue
        if label in OPERATIONS.values() and len(fields) != 1:
            raise ValueError("Ambiguous column")
        if not teacher:
            seen.add(key)
        labels[key] = (label, req)
    for item in labels.values():
        if item:
            groups[item[0]].append(item[1])
    rng = random.Random(SEED)
    splits = {"train": [], "validation": []}
    for label, group in sorted(groups.items()):
        rng.shuffle(group)
        limit = {"clarify": 245, "python": 280, "describe_dataset": 156}.get(label, 140)
        if teacher:
            limit = len(group)
        threshold = max(6, limit // 20) if teacher else 6
        for idx, req in enumerate(group[:limit]):
            name = "validation" if idx < threshold else "train"
            splits[name].append(
                dict(
                    id=f"{label}-{idx}",
                    request=req,
                    answer=json.dumps(decision(label), separators=(",", ":")),
                )
            )
    info = dict(
        seed=SEED,
        tokenizer=tok.fingerprint,
        source=sha256(source / "source.json"),
        quiz=sha256(quiz),
        column_aliases=True,
        tool_prompt=ROUTE,
        splits={},
    )
    if teacher:
        info.update(
            teacher=stats,
            teacher_calls=count(teacher / "tools"),
            extra_quiz=sha256(extra_quiz) if extra_quiz else None,
        )
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in splits.items():
        path = output / (name + ".jsonl")
        with path.open("x", encoding="utf-8") as f:
            for entry in rows:
                print(json.dumps(entry), file=f)
        info["splits"][name] = dict(
            sha256=sha256(path),
            rows=len(rows),
            labels=collections.Counter(r["id"].split("-")[0] for r in rows),
        )
    write_json(output / "source.json", info)
    print(info["splits"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "quiz", "output", "tokenizer", "teacher", "extra-quiz"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument(
        "--generate",
        type=int,
        help="Paid decision batches; requires --max-cents and a completed workflow round",
    )
    parser.add_argument("--max-cents", type=int)
    args = parser.parse_args()
    if args.generate is not None:
        if not args.teacher or not args.max_cents:
            parser.error("generate requires teacher work directory and budget")
        prior = json.loads((args.teacher.parent / "usage.json").read_text())
        costs = usage(args.teacher)
        if not all(r["calls"] for r in costs.values()) or prior["peak"] + sum(
            r["peak_usd"] for r in costs.values()
        ) + args.max_cents / 100 > min(prior["cap"], 45):
            parser.error("Insufficient unreserved budget or missing prior usage")
        apply_budget(
            args.teacher, "tools", args.generate, teacher_request, args.max_cents
        )
    else:
        if not all([args.source, args.quiz, args.output, args.tokenizer]):
            parser.error("build requires source, quiz, output and tokenizer")
        build(
            args.source,
            args.quiz,
            args.output,
            args.tokenizer,
            args.teacher,
            args.extra_quiz,
        )
