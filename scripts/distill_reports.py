#!/usr/bin/env python3
"""Bounded Flash distillation for compositional filtering and reporting."""

import argparse
import ast
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analytics_tasks import Example
from scripts.distill_analyst import cached_response, write_json
from scripts.download_python_data import sha256
from scripts.prepare_analyst import TRAIN, verify
from scripts.prepare_expansion import Screen, instruction_key, shape
from scripts.prepare_practice import SEED

DOMAINS = TRAIN + (
    ("hotel stays", "city", "tier", "bill", "nights"),
    ("store visits", "location", "day", "minutes", "spend"),
    ("vehicle rentals", "branch", "model", "mileage", "fuel"),
    ("loyalty activity", "market", "level", "points", "visits"),
    ("freight quotes", "origin", "destination", "price", "distance"),
    ("class attendance", "class_id", "teacher", "expected", "present"),
    ("support queues", "desk", "priority", "opened", "resolved"),
    ("print jobs", "printer", "user", "pages", "copies"),
    ("stock checks", "aisle", "sku", "counted", "expected"),
    ("media campaigns", "network", "audience", "reach", "cost"),
    ("training sessions", "coach", "course", "capacity", "attendees"),
    ("ticket sales", "event", "section", "tickets", "gross"),
)
MODEL = "deepseek-flash"
BATCH = 16
OUTPUT = 3072
MAX_BYTES = 7500
# Millionths of a cent, uncached peak price. Reserve before submitting a batch.
RESERVE = (MAX_BYTES + 1024) * 30 + OUTPUT * 120


def operations(field, key):
    # The first expression is canonical. Alternatives are independently
    # authored equivalences for nonempty, finite, numeric input lists.
    yield f"total {field}", "sum(v)"
    yield f"average {field}", "mean(v)", "sum(v) / len(v)", "statistics.mean(v)"
    yield f"median {field}", "median(v)", "statistics.median(v)"
    yield f"maximum {field}", "max(v)"
    yield f"minimum {field}", "min(v)"
    yield f"{field} range (max minus min)", "max(v) - min(v)"
    yield f"number of distinct {field} values", "len(set(v))"
    yield (
        f"top 3 {field} values descending, keep ties",
        "sorted(v,reverse=True)[:3]",
        "sorted(v)[::-1][:3]",
    )
    yield f"lowest 3 {field} values ascending, keep ties", "sorted(v)[:3]"
    yield f"total magnitude of {field}", "sum(abs(x) for x in v)", "sum(map(abs,v))"
    yield (
        f"positive {field} count",
        "sum(x > 0 for x in v)",
        "sum(1 for x in v if x > 0)",
    )
    yield (
        f"negative {field} count",
        "sum(x < 0 for x in v)",
        "sum(1 for x in v if x < 0)",
    )
    yield f"sorted distinct {field} values ascending", "sorted(set(v))"
    yield f"last minus first {field} in input order", "v[-1] - v[0]"
    yield (
        f"number of distinct {key} labels",
        "len(g)",
        "len(set(g))",
        "len(g.keys())",
        "len(set(g.keys()))",
    )
    yield (
        f"sorted distinct {key} labels ascending",
        "sorted(g)",
        "sorted(g.keys())",
        "sorted(set(g))",
        "sorted(set(g.keys()))",
    )
    for label, fn in [
        ("sum", "sum"),
        ("average", "mean"),
        ("minimum", "min"),
        ("maximum", "max"),
        ("median", "median"),
        ("count of entries", "len"),
    ]:
        body = f"{{k: {fn}(a) for k, a in g.items()}}"
        alt = [body.replace("mean(a)", "sum(a)/len(a)")] if fn == "mean" else []
        yield (f"{label} of {field} by {key} as a dictionary", body, *alt)
    yield (
        f"count of distinct {field} values by {key} as a dictionary",
        "{k:len(set(a)) for k,a in g.items()}",
    )
    yield (
        f"range of {field} by {key} as a dictionary",
        "{k:max(a)-min(a) for k,a in g.items()}",
    )


def filters(field, other, key, tag):
    yield f"{other} greater than 10", f"r[{other!r}] > 10"
    yield f"{other} at least 5", f"r[{other!r}] >= 5"
    yield f"{other} less than 25", f"r[{other!r}] < 25"
    yield f"{other} at most 20", f"r[{other!r}] <= 20"
    yield f"{other} is nonzero", f"r[{other!r}] != 0"
    yield f"{field} is not null", f"r[{field!r}] is not None"
    yield (
        f"{key} is not blank after stripping whitespace",
        f'r[{key!r}].strip() != ""',
        f"r[{key!r}].strip()",
        f"bool(r[{key!r}].strip())",
    )
    yield f"{key} starts with uppercase A", f'r[{key!r}].startswith("A")'
    yield f"{tag} equals East", f'r[{tag!r}] == "East"'
    yield f"{tag} is not West", f'r[{tag!r}] != "West"'
    yield (
        f"{tag} is North or South",
        f'r[{tag!r}] in ("North", "South")',
        f'r[{tag!r}] in ["North","South"]',
        f'r[{tag!r}] in {{"North", "South"}}',
    )
    yield "year is 2023", "r['year']==2023"
    yield "year is 2024 or later", "r['year']>=2024"
    yield (
        f"{other} from 1 through 15 inclusive",
        f"1 <= r[{other!r}] <= 15",
        f"r[{other!r}] >= 1 and r[{other!r}] <= 15",
    )
    yield (
        f"year is 2025 and {other} is positive",
        f"r['year'] == 2025 and r[{other!r}] > 0",
    )
    yield (
        f"{tag} equals Central and {other} is at least 2",
        f'r[{tag!r}] == "Central" and r[{other!r}] >= 2',
    )


def jobs():
    rng = random.Random(SEED)
    jobs = []
    for domain, k1, k2, f1, f2 in DOMAINS:
        for field, other in [(f1, f2), (f2, f1)]:
            for key, tag in [(k1, k2), (k2, k1)]:
                pairs = [
                    (pred, op)
                    for pred in filters(field, other, key, tag)
                    for op in operations(field, key)
                ]
                rng.shuffle(pairs)
                for i in range(0, len(pairs), BATCH):
                    jobs.append(
                        ((domain, field, other, key, tag), pairs[i : i + BATCH])
                    )
    rng.shuffle(jobs)
    return jobs


def request(job):
    (domain, field, other, key, tag), pairs = job
    message = (
        "For data analysts, independently solve each contract and write one concise natural English business question. Return JSON only: "
        '{"answers":[[integer_id,"question","predicate","result"],...]}. Each question must capture the exact filter, metric and grouping, using the actual column names, with no I/O or code. '
        "Use Python expressions only. The predicate tests one dict r with literal keys; use chained comparisons for ranges. "
        "For the result, v is the nonempty list of filtered measure numbers, in input order; g is a dictionary from group string to list of filtered measure numbers. "
        "Return ONLY the result expression. Use v for scalar metrics and lists of numbers; use g for group reports or labels. "
        "Use builtins, mean and median (already imported from statistics). Use x as iterator over v. For grouped dict results use a comprehension over g.items() with variables k,a. "
        "No modules, I/O, comments or explanations. No rounding. For top or bottom N slice a sorted list. All matches retain original group strings, and there is at least one match."
    )
    public = dict(
        domain=domain,
        measure=field,
        other_number=other,
        group=key,
        other_string=tag,
        year="integer",
        tasks=[[i, p[0], o[0]] for i, (p, o) in enumerate(pairs)],
    )
    body = dict(
        model=MODEL,
        max_tokens=OUTPUT,
        temperature=0.4,
        thinking={"type": "disabled"},
        response_format={"type": "json_object"},
        messages=[
            dict(role="system", content=message),
            dict(role="user", content=json.dumps(public)),
        ],
    )
    if len(pairs) != BATCH or len(json.dumps(body).encode()) > MAX_BYTES:
        raise ValueError("Invalid request size")
    return body


def cache_path(work, i):
    return work / f"{i:04}.json"


def generate(work, count, max_cents):
    plans = jobs()
    if (
        not 0 < count <= len(plans)
        or not 0 < max_cents <= 4700
        or count * RESERVE > max_cents * 1_000_000
    ):
        raise ValueError("Invalid volume or peak cost reservation")
    work.mkdir(exist_ok=True, parents=True)

    def send(i):
        if (work / "STOP").exists():
            raise InterruptedError("Stopped between batches")
        cached_response(cache_path(work, i), request(plans[i]))

    # Limit outstanding requests. An uncertain charge leaves a .request file;
    # do not resubmit it, even after an interruption.
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, count, 16):
            list(pool.map(send, range(start, min(start + 16, count))))


def match(text, refs):
    if not isinstance(text, str) or not text.isprintable() or len(text) > 180:
        return None
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return None
    for ref in refs:
        if ast.dump(tree) == ast.dump(ast.parse(ref, mode="eval")):
            return ref
    return None


def samples(work, count, stats):
    plans = jobs()
    if not 0 < count <= len(plans):
        raise ValueError("Invalid volume")
    for i, job in enumerate(plans[:count]):
        path = cache_path(work, i)
        doc = json.loads(path.read_text())
        if (
            doc["request_sha256"]
            != hashlib.sha256(json.dumps(request(job)).encode()).hexdigest()
            or doc["model"] != MODEL
        ):
            raise ValueError(f"Inconsistent teacher cache: {path}")
        stats["prompt"] += doc["usage"]["prompt_tokens"]
        stats["completion"] += doc["usage"]["completion_tokens"]
        stats["requested"] += BATCH
        try:
            items = json.loads(doc["content"])["answers"]
            if (
                doc["finish"] != "stop"
                or len(items) != BATCH
                or sorted(a[0] for a in items) != list(range(BATCH))
                or any(len(a) != 4 for a in items)
            ):
                raise ValueError("Malformed reply")
        except (KeyError, IndexError, ValueError, TypeError):
            stats["malformed"] += BATCH
            continue
        for n, question, pred, expr in items:
            if (
                type(n) is not int
                or not isinstance(question, str)
                or not 12 <= len(question) <= 300
                or not question.isprintable()
                or "<|" in question
            ):
                stats["malformed"] += 1
                continue
            contract, operation = job[1][n]
            condition = match(pred, contract[1:])
            result = match(expr, operation[1:])
            if not condition or not result:
                stats["predicate" if not condition else "result"] += 1
                continue
            stats["matched"] += 1
            yield (
                i * BATCH + n,
                job[0],
                question,
                contract[0],
                operation[0],
                condition,
                result,
            )


def oracle(op, pairs):
    values = [n for _, n in pairs]
    ordered = sorted(values)
    labels = sorted(set(k for k, _ in pairs))
    scalar = (
        math.fsum(values),
        statistics.fmean(values),
        statistics.median(values),
        ordered[-1],
        ordered[0],
        ordered[-1] - ordered[0],
        len(dict.fromkeys(values)),
        ordered[::-1][:3],
        ordered[:3],
        math.fsum(abs(n) for n in values),
        len([n for n in values if n > 0]),
        len([n for n in values if n < 0]),
        sorted(dict.fromkeys(values)),
        values[-1] - values[0],
        len(labels),
        labels,
    )
    if op < len(scalar):
        return scalar[op]
    metric = (
        math.fsum,
        statistics.fmean,
        min,
        max,
        statistics.median,
        len,
        lambda a: len(dict.fromkeys(a)),
        lambda a: max(a) - min(a),
    )[op - len(scalar)]
    return {key: metric([n for k, n in pairs if k == key]) for key in labels}


def fixtures(schema, filter_id, op_id):
    # Expected matches come from an independent truth table. Repeat and
    # reverse the rows so first/last, multiplicities and ties all matter.
    _, field, other, key, tag = schema
    rows = []
    for i in range(30):
        label = ["A1", "B2", "  ", "A3", "C"][i % 5]
        category = ["North", "West", "Central", "East", "South"][(i // 2) % 5]
        value = [0, 4, -3.5, 4, 2, 7, -2][i % 7]
        if filter_id == 5 and i % 4 == 0:
            value = None
        amount = [0, 1, -1, 2, 5, 10, 11, 15, 16, 20, 25, 26][i % 12]
        year = 2022 + (i % 4)
        selected = (
            amount >= 11,
            amount > 4,
            amount <= 24,
            amount < 21,
            amount not in (0,),
            value is not None,
            label != "  ",
            label in ("A1", "A3"),
            category == "East",
            category != "West",
            category in ("South", "North"),
            year == 2023,
            year in (2024, 2025),
            amount in range(1, 16),
            year == 2025 and amount >= 1,
            category == "Central" and amount > 1,
        )[filter_id]
        rows.append(
            (
                dict(
                    [
                        (field, value),
                        (other, amount),
                        (key, label),
                        (tag, category),
                        ("year", year),
                    ]
                ),
                selected,
            )
        )
    only = next(r for r in rows if r[1])
    for batch in (rows, rows[::-1] + rows[1:8], [only]):
        pairs = [(r[key], r[field]) for r, keep in batch if keep]
        yield json.dumps([r for r, _ in batch]), oracle(op_id, pairs)


def script(schema, condition, result):
    _, field, _, key, _ = schema
    header = "import json\nimport sys\n"
    if "mean(" in result or "median(" in result:
        header += "from statistics import mean, median\n"
    header += "\nrows = json.load(sys.stdin)\n"
    result = result.replace("statistics.", "")
    if any(
        isinstance(node, ast.Name) and node.id == "g"
        for node in ast.walk(ast.parse(result))
    ):
        body = f"g = {{}}\nfor r in rows:\n    if {condition}:\n        g.setdefault(r[{key!r}], []).append(r[{field!r}])\n"
    else:
        body = f"v = [r[{field!r}] for r in rows if {condition}]\n"
    return header, body + "result = ", result, "\nprint(json.dumps(result))\n"


def verified_script(schema, filter_name, metric, condition, result):
    # Never interpolate a teacher answer or question into executed source.
    # Re-select *local* strings, including the field names, from closed sets.
    if schema not in SCHEMAS:
        raise ValueError("Unknown schema")
    _, field, other, key, tag = schema
    fi, pred = next(
        (i, c[c.index(condition)])
        for i, c in enumerate(filters(field, other, key, tag))
        if c[0] == filter_name and condition in c[1:]
    )
    oi, expr = next(
        (i, c[c.index(result)])
        for i, c in enumerate(operations(field, key))
        if c[0] == metric and result in c[1:]
    )
    parts = script(schema, pred, expr)
    for inputs, expected in fixtures(schema, fi, oi):
        verify(Example("reports", metric, "".join(parts), expected), inputs)
    return parts


SCHEMAS = {schema for schema, _ in jobs()}


def example(parts, prompt, rng):
    header, body, expression, end = parts
    source = "".join(parts)
    comment = "# " + prompt + "\n"
    mode = rng.choices(["prompt", "prefix", "infill"], weights=[5, 3, 2])[0]
    if mode == "prompt":
        return dict(mode=mode, prompt=prompt), source
    if mode == "prefix":
        cut = rng.choice([len(header), len(header + body), len(header)])
        return dict(mode=mode, prefix=comment + source[:cut]), source[cut:]
    return dict(mode=mode, prefix=comment + header + body, suffix=end), expression


def build(work, count, output, exclude, tokenizer):
    from language_model.tokenizer_hf import HFTokenizer

    screen = Screen()
    for key in exclude:
        screen.reserve(key)
    rng = random.Random(SEED)
    stats = Counter()
    shapes = set()
    seen = set()
    domain_split = {r[0] for r in DOMAINS[-2:]}
    output.mkdir(parents=True, exist_ok=False)
    paths = {name: output / (name + ".jsonl") for name in ("train", "validation")}
    with paths["train"].open("x") as train, paths["validation"].open("x") as val:
        for index, schema, question, cond, metric, pred, result in samples(
            work, count, stats
        ):
            domain, field, other, key, tag = schema
            numbers = (
                f"{field} (number or null)"
                if cond.endswith("is not null")
                else f"numeric {field}"
            )
            # Include the binding contract. A matched expression does not prove
            # the free-text teacher question mentions every boundary condition.
            prompt = f"{question} For {domain}, read a JSON list from stdin: {numbers}, numeric {other}, strings {key} and {tag}, integer year. Filter: {cond}. Print {metric} as JSON. At least one row matches."
            if metric.startswith("total magnitude"):
                prompt += " Use absolute values."
            parts = verified_script(schema, cond, metric, pred, result)
            source = "".join(parts)
            digest = hashlib.sha256(source.encode()).digest()
            sig = shape(ast.parse(source))
            fingerprint = instruction_key(prompt)
            if (
                sig in screen.shapes
                or fingerprint in screen.prompts
                or instruction_key(question) in screen.prompts
            ):
                stats["excluded"] += 1
                continue
            if digest in seen:
                stats["duplicate_code"] += 1
                continue
            seen.add(digest)
            shapes.add(sig)
            screen.prompts.add(fingerprint)
            request, answer = example(parts, prompt, rng)
            split = "validation" if domain in domain_split else "train"
            stats[split] += 1
            stats[split + "_" + request["mode"]] += 1
            print(
                json.dumps(
                    dict(id=index, source=MODEL, request=request, answer=answer)
                ),
                file=val if split == "validation" else train,
            )
    if not stats["train"] or not stats["validation"]:
        raise ValueError("Empty split")
    stats["shapes"] = len(shapes)
    report = dict(
        model=MODEL,
        tokenizer=HFTokenizer(str(tokenizer)).fingerprint,
        seed=SEED,
        excluded=screen.excluded,
        counts=stats,
        validation_domains=sorted(domain_split),
        splits={k: dict(sha256=sha256(v)) for k, v in paths.items()},
        responses=hashlib.sha256(
            "".join(sha256(cache_path(work, i)) for i in range(count)).encode()
        ).hexdigest(),
    )
    write_json(output / "source.json", report)
    print(stats)


def mix(reports, pro, practice, output):
    # Keep the selected report validation split unchanged. Do not reuse Pro
    # validation or the earlier practice validation, which share task families.
    output.mkdir(parents=True, exist_ok=False)
    report = json.loads((reports / "source.json").read_text())
    sources = {}
    paths = {name: output / (name + ".jsonl") for name in ("train", "validation")}
    with paths["train"].open("xb") as dest:
        for name, src in [("reports", reports), ("pro", pro), ("practice", practice)]:
            info = json.loads((src / "source.json").read_text())
            train = src / "train.jsonl"
            if (
                info["tokenizer"] != report["tokenizer"]
                or sha256(train) != info["splits"]["train"]["sha256"]
            ):
                raise ValueError(f"Changed training inputs: {name}")
            sources[name] = sha256(src / "source.json")
            dest.write(train.read_bytes())
    validation = reports / "validation.jsonl"
    if sha256(validation) != report["splits"]["validation"]["sha256"]:
        raise ValueError("Changed reporting validation split")
    paths["validation"].write_bytes(validation.read_bytes())
    write_json(
        output / "source.json",
        dict(
            tokenizer=report["tokenizer"],
            sources=sources,
            validation_domains=report["validation_domains"],
            splits={k: dict(sha256=sha256(v)) for k, v in paths.items()},
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "audit", "build", "mix"))
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--batches", type=int, default=0)
    parser.add_argument("--pro", type=Path)
    parser.add_argument("--practice", type=Path)
    parser.add_argument("--max-cents", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--exclude", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "generate":
        generate(args.work, args.batches, args.max_cents)
    elif args.action == "mix":
        if not args.pro or not args.practice or not args.output:
            parser.error("mix requires --pro, --practice and --output")
        mix(args.work, args.pro, args.practice, args.output)
    elif args.action == "build":
        if not args.output or not args.tokenizer or not args.exclude:
            parser.error("build requires --output, --tokenizer and --exclude")
        build(args.work, args.batches, args.output, args.exclude, args.tokenizer)
    else:
        stats = Counter()
        for _ in samples(args.work, args.batches, stats):
            pass
        print(
            stats,
            "Peak USD",
            (0.30 * stats["prompt"] + 1.2 * stats["completion"]) / 1e6,
        )


if __name__ == "__main__":
    main()
