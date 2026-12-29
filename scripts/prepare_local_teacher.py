#!/usr/bin/env python3
"""Distill names and phrasing, never source code, from cached local responses."""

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
from scripts.analytics_tasks import Example
from scripts.distill_analyst import write_json
from scripts.download_python_data import sha256
from scripts.prepare_analyst import verify
from scripts.prepare_grounding import MODES, SKILLS, example
from scripts.prepare_practice import INPUTS, SEED, metrics, requests

OPERATIONS = tuple(metrics())
NAME = re.compile(r"[a-z]{2,18}(?:_[a-z]{2,18}){1,2}")
QUESTION = re.compile(
    r"(?:For|In|From|Using|With|Looking at) (?:our|the) [a-z ]{3,48}, "
    r"(?:calculate|determine|compute|find|report|assess|derive) the METRIC (?:of|for) FIELD[.]"
)
FUNCTION = re.compile(
    r"(?:Create|Define|Implement|Write|Develop|Build|Add) SIGNATURE (?:to|that|so it) "
    r"(?:return|output|provide|deliver|compute|produce)s? the METRIC[.]"
)
PAIR = (
    (
        "first total minus the second total",
        "sum(x) - sum(y)",
        lambda x, y: sum(a - b for a, b in zip(x, y, strict=True)),
    ),
    (
        "sum of row-wise products",
        "sum(a * b for a, b in zip(x, y))",
        lambda x, y: sum(x[i] * y[i] for i in range(len(x))),
    ),
    (
        "sum of the first field where the second is positive",
        "sum(a for a, b in zip(x, y) if b > 0)",
        lambda x, y: sum(x[i] for i in range(len(x)) if y[i] > 0),
    ),
    (
        "count of rows where the first field exceeds the second",
        "sum(a > b for a, b in zip(x, y))",
        lambda x, y: len([i for i in range(len(x)) if x[i] > y[i]]),
    ),
)


def collect(cache, excluded):
    pools = {key: set() for key in ("fields", "functions", "questions", "requests")}
    sources = {}
    models = set()
    for path in sorted(cache.glob("[0-9][0-9][0-9].json")):
        record = json.loads(path.read_text())
        request = path.with_suffix(".request.json")
        if (
            record["done_reason"] != "stop"
            or record["request_sha256"] != sha256(request)
            or record["index"] != int(path.stem)
            or json.loads(request.read_text())["model"] != record["model"]
        ):
            raise ValueError("Teacher request incomplete or changed")
        sources[path.name] = sha256(path)
        models.add((record["model"], record["digest"]))
        data = json.loads(record["response"])
        for key, pattern in zip(pools, (NAME, NAME, QUESTION, FUNCTION), strict=True):
            if not isinstance(data[key], list):
                raise ValueError("Expected lists of names and templates")
            for item in data[key]:
                if (
                    isinstance(item, str)
                    and pattern.fullmatch(item)
                    and item not in excluded
                ):
                    pools[key].add(item)
    if len(models) != 1 or not all(pools.values()):
        raise ValueError("Need a single identifiable teacher and all four pools")
    return {k: sorted(v) for k, v in pools.items()}, models.pop(), sources


def names(pool, used, count, rng):
    """Use teacher names first, then new combinations of the same vocabulary."""
    ordered = list(pool)
    rng.shuffle(ordered)
    result = []
    for _ in range(count * 20):
        if ordered:
            value = ordered.pop()
        else:
            a = rng.choice(pool).split("_")[0]
            b = rng.choice(pool).split("_")[-1]
            value = f"{a}_{b}"
        if value not in used:
            result.append(value)
            used.add(value)
        if len(result) == count:
            rng.shuffle(result)
            return result
    raise ValueError("Not enough distinct identifiers")


def paired(index):
    # Never compile or execute any teacher-provided text, even a single name.
    phrase, expr, ref = PAIR[index]
    head = "import json\nimport sys\n\nrows = json.load(sys.stdin)\n"
    tail = "\nprint(json.dumps(result))\n"
    body = (
        "x = [r['left_amount'] for r in rows]\n"
        "y = [r['right_amount'] for r in rows]\nresult = " + expr
    )
    for x in INPUTS:
        y = [v - 1 for v in reversed(x)]
        data = [dict(left_amount=a, right_amount=b) for a, b in zip(x, y, strict=True)]
        verify(Example("pair", phrase, head + body + tail, ref(x, y)), json.dumps(data))
    return phrase, head, body, tail


def render(skill, mode, name, fixed, change_fn, op, phrase, style, wording):
    if skill == "pair":
        _, head, body, tail = paired(op)
        body = body.replace("left_amount", name).replace("right_amount", fixed)
        question = (
            f"Read JSON records with `{name}` and `{fixed}` from stdin. Print the {phrase} as JSON.",
            f"For columns `{name}` and `{fixed}`, compute the {phrase}. Read a JSON list on stdin; output JSON.",
            f"Given a JSON array on standard input with `{name}` then `{fixed}`, report the {phrase} as JSON.",
        )[style]
        prefix = "# " + question + "\n" + head
        return requests(
            (question, head + body + tail, prefix, body + tail, prefix, body, tail)
        )[mode]
    operation = OPERATIONS[op]
    if skill == "function":
        words, recipe, reference = operation
        # Preserve the signature's tokenization even after `return` or `in`.
        # A space can fuse with part of an identifier in byte-level BPE.
        if recipe.startswith("{v}") or " {v}" in recipe:
            operation = words, recipe.replace("{v}", "({v})"), reference
    _, sample = example(
        skill, "local_input", "local_fixed", change_fn, operation, style
    )
    question = sample[0]
    if wording:
        if skill == "function":
            fn, arg = (
                ("local_input", "local_fixed")
                if change_fn
                else ("local_fixed", "local_input")
            )
            question = wording.replace("SIGNATURE", f"{fn}({arg})")
            question += " The function takes a nonempty numeric list and must return the result."
        else:
            question = wording.replace("FIELD", "`local_input`")
            question += " Read a nonempty JSON array from stdin and print JSON."
            if skill == "workflow":
                question += " Skip nulls. At least one number remains."
        question = question.replace("METRIC", phrase)
    else:
        question = question.replace(operation[0][style], phrase)
    # Substitute only after independent verification of the fixed recipe.
    sub = {"local_input": name, "local_fixed": fixed}
    parts = []
    for text in sample:
        text = text.replace(sample[0], question)
        parts.append(
            re.sub(r"\b(?:local_input|local_fixed)\b", lambda m: sub[m[0]], text)
        )
    return requests(parts)[mode]


def build(cache, output, tok, excluded, rounds=96, validation_rounds=6):
    if min(rounds, validation_rounds) < 1:
        raise ValueError("Expected positive rounds")
    pools, teacher, sources = collect(cache, excluded)
    rng = random.Random(SEED)
    # One two-field grid per round in addition to all nine task-mode cells.
    total = rounds + validation_rounds
    used = set(excluded) | {"local_input", "local_fixed", "left_amount", "right_amount"}
    funcs = names(pools["functions"], used, 4 * total, rng)
    fields = names(pools["fields"], used, 20 * total, rng)
    metadata = dict(
        grounding=1,
        tokenizer=tok.fingerprint,
        seed=SEED,
        teacher=teacher,
        pools={k: len(v) for k, v in pools.items()},
        sources=sources,
        splits={},
    )
    output.mkdir(parents=True, exist_ok=False)
    for split, count in (("train", rounds), ("validation", validation_rounds)):
        valid = split == "validation"
        path = output / (split + ".jsonl")
        choices = {}
        for size in (len(PAIR), len(OPERATIONS)):
            pairs = itertools.combinations(range(size), 2)
            choices[size] = [
                (a, b) for a, b in pairs if (b - a in (1, size - 1)) == valid
            ]
            rng.shuffle(choices[size])
        direct = phrased = grids = 0
        with path.open("x", encoding="utf-8") as stream:
            for n in range(count):
                cells = list(itertools.product(SKILLS, range(len(MODES))))
                cells.append(("pair", n % len(MODES)))
                for skill, mode in cells:
                    fn = skill == "function"
                    change_fn = fn and mode == 0
                    pool = funcs if change_fn else fields
                    keys = pool.pop(), pool.pop()
                    fixed = None
                    if fn or skill == "pair":
                        fixed = (funcs if fn and not change_fn else fields).pop()
                    direct += sum(
                        k in pools["fields"] or k in pools["functions"]
                        for k in (*keys, fixed)
                        if k
                    )
                    size = len(PAIR) if skill == "pair" else len(OPERATIONS)
                    pairs = choices[size]
                    pair = pairs[(n if skill == "pair" else grids - n) % len(pairs)]
                    style = 2 if valid else rng.randrange(2)
                    wording = None
                    if not valid and skill != "pair" and rng.random() < 0.55:
                        wording = rng.choice(pools["requests" if fn else "questions"])
                        phrased += 4
                    for name, op in itertools.product(keys, pair):
                        if skill == "pair":
                            operation = phrase = PAIR[op][0]
                        else:
                            words = OPERATIONS[op][0]
                            operation, phrase = words[0], words[style]
                        request, answer = render(
                            skill,
                            mode,
                            name,
                            fixed,
                            change_fn,
                            op,
                            phrase,
                            style,
                            wording,
                        )
                        row = dict(
                            grid=f"{split}-{grids}",
                            skill=skill,
                            name=name,
                            fixed=fixed,
                            operation=operation,
                            phrase=phrase,
                            request=request,
                            answer=answer,
                        )
                        print(json.dumps(row), file=stream)
                    grids += 1
        metadata["splits"][split] = dict(
            sha256=sha256(path),
            grids=grids,
            examples=grids * 4,
            checks=grids * 4 * len(INPUTS),
            direct_names=direct,
            teacher_requests=phrased,
        )
    write_json(output / "source.json", metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--exclude", type=Path, help="JSON list of reserved identifiers"
    )
    args = parser.parse_args()
    excluded = set(json.loads(args.exclude.read_text())) if args.exclude else set()
    result = build(args.cache, args.output, HFTokenizer(args.tokenizer), excluded)
    print(result["splits"])


if __name__ == "__main__":
    main()
