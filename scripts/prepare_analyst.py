#!/usr/bin/env python3
"""Generate and check single-file analyst scripts. Only local recipes are run."""

import argparse
import ast
import csv
import io
import json
import math
import statistics
import sys
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.data.code_samples import infill_prompt
from language_model.tokenizer_hf import HFTokenizer
from scripts.analytics_tasks import (
    HELD_OUT,
    IDEAS,
    Analytics,
    Example,
    Learning,
    Records,
)
from scripts.prepare_python import CONTEXT, encode, fingerprint, instruction_ids

# Each row gives a business context, two grouping keys and two measures.
TRAIN = (
    ("deliveries", "depot", "carrier", "distance_km", "minutes"),
    ("invoices", "account", "currency", "subtotal", "tax"),
    ("web events", "browser", "campaign", "duration", "clicks"),
    ("shipments", "warehouse", "service", "weight", "freight"),
    ("retail receipts", "store", "department", "units", "margin"),
    ("manufacturing", "plant", "product", "defects", "output"),
    ("ad spend", "source", "creative", "impressions", "cost"),
    ("bookings", "hotel", "room_type", "nights", "rate"),
    ("inventory", "supplier", "category", "on_hand", "reorder_level"),
    ("operations", "site", "team", "downtime", "incidents"),
    ("subscriptions", "plan", "country", "seats", "monthly_fee"),
    ("energy use", "building", "meter", "kwh", "charge"),
    ("commutes", "route", "station", "delay", "passengers"),
    ("project logs", "project", "owner", "hours", "budget"),
    ("orders", "sales_rep", "territory", "price", "discount"),
    ("fulfillment", "vendor", "zone", "packages", "fees"),
    ("returns", "reason", "brand", "quantity", "credit"),
    ("service calls", "queue", "agent", "wait_seconds", "talk_seconds"),
    ("file transfers", "host", "protocol", "bytes", "latency"),
    ("product trials", "cohort", "platform", "sessions", "signups"),
)
VALID = (
    ("maintenance", "technician", "asset", "parts", "labor"),
    ("courses", "campus", "subject", "enrollment", "capacity"),
    ("air travel", "airport", "airline", "miles", "fare"),
)


@dataclass(frozen=True)
class Table:
    domain: str
    key: str
    field: str
    fmt: str
    cutoff: int | None

    def inputs(self):
        # Both fixtures include invalid records. The first also has a quoted
        # delimiter, repeated labels, a legitimate zero and a negative value.
        for pairs in (
            [
                (" B ", 9),
                ("A", 7),
                ("C, D", 0),
                ("B", 15),
                (" A", -4),
                ("B", 15),
                ("A", 22),
                ("C, D", 31),
                ("A", "bad"),
                (" ", 99),
                ("E", ""),
            ],
            [
                ("west", ""),
                ("east", 2.5),
                ("west", 6),
                ("east ", 11.5),
                ("west", 21),
                ("", 19),
            ],
            [("01", 7), ("NA", 9), ("0", "inf"), ("1", "NaN"), ("Z", "-inf")],
            [("empty", ""), ("  ", 5)],
        ):
            rows = [{self.key: k, self.field: v} for k, v in pairs]
            if self.fmt == "CSV":
                stream = io.StringIO()
                writer = csv.DictWriter(stream, fieldnames=[self.key, self.field])
                writer.writeheader()
                writer.writerows(rows)
                text = stream.getvalue()
            else:
                text = json.dumps(rows)
            valid = [
                (k.strip(), float(v))
                for k, v in pairs
                if k.strip()
                and isinstance(v, (int, float))
                and (self.cutoff is None or v > self.cutoff)
            ]
            yield text, valid

    def recipes(self, rows):
        k, v = self.key, self.field
        spec = f"Read {self.domain} as {self.fmt} from stdin ({k}, {v}). Strip {k}, skip blank keys and nonnumeric or non-finite {v}."
        prompt = (
            spec
            if self.cutoff is None
            else spec + f" Keep only {v} above {self.cutoff}."
        )
        grouped = {
            key: [value for name, value in rows if name == key]
            for key in sorted({key for key, _ in rows})
        }
        csv_input = self.fmt == "CSV"
        read = (
            f'pd.read_csv(sys.stdin, keep_default_na=False, dtype={{"{k}": str}})'
            if csv_input
            else f'pd.DataFrame(json.load(sys.stdin), columns=["{k}", "{v}"])'
        )
        base = (
            "import sys\n"
            + ("" if csv_input else "import json\n")
            + "import pandas as pd\n\n"
            f"df = {read}\n"
            f'df["{k}"] = df["{k}"].fillna("").astype(str).str.strip()\n'
            f'df["{v}"] = pd.to_numeric(df["{v}"], errors="coerce")\n'
            f'df = df[df["{v}"].abs() < float("inf")]\n'
            f'df = df[df["{k}"] != ""]\n'
        )
        if self.cutoff is not None:
            base += f'df = df[df["{v}"] > {self.cutoff}]\n'
        by = f'df.groupby("{k}")["{v}"]'
        for op, fn, label in [
            ("sum", sum, "total"),
            ("mean", statistics.mean, "average"),
            ("count", len, "count"),
            ("min", min, "minimum"),
            ("max", max, "maximum"),
            ("median", statistics.median, "median"),
            ("nunique", lambda x: len(set(x)), "distinct count"),
        ]:
            expected = {name: fn(values) for name, values in grouped.items()}
            query = f"{prompt} Use pandas. Print the {label} of {v} by {k} as a JSON object."
            code = base + f"summary = {by}.{op}()\nprint(summary.to_json())\n"
            yield Example("group", query, code, expected)
        yield Example(
            "clean",
            f"{prompt} Use pandas to remove duplicate pairs and write the two columns to stdout as CSV in first-seen order, with headers.",
            base
            + f'df[["{k}", "{v}"]].drop_duplicates().to_csv(sys.stdout, index=False)\n',
            [(k, v), *dict.fromkeys(rows)],
            "csv",
        )
        yield Example(
            "report",
            f"{prompt} Use pandas. Write a CSV to stdout with columns {k}, count and sum of {v}, sorted by {k}.",
            base
            + f'report = {by}.agg(["count", "sum"]).reset_index()\nreport.to_csv(sys.stdout, index=False)\n',
            [
                (k, "count", "sum"),
                *((name, len(xs), sum(xs)) for name, xs in grouped.items()),
            ],
            "csv",
        )
        yield Example(
            "report",
            f"{prompt} Use pandas. Show the top three {k} by total {v} as a JSON object, ties by ascending key.",
            base
            + f'totals = {by}.sum().sort_values(ascending=False, kind="stable")\nprint(totals.head(3).to_json())\n',
            dict(
                sorted(
                    ((name, sum(xs)) for name, xs in grouped.items()),
                    key=lambda x: -x[1],
                )[:3]
            ),
            "ranked",
        )
        yield Example(
            "report",
            f'{prompt} Use pandas. Print Markdown bullets in {k} order, one per group: "- key: total". Format total {v} with two decimals.',
            base
            + f'for name, total in {by}.sum().items():\n    print(f"- {{name}}: {{total:.2f}}")\n',
            "".join(f"- {name}: {sum(xs):.2f}\n" for name, xs in grouped.items()),
            "text",
        )
        yield Example(
            "clean",
            f"{prompt} Use pandas. Print each row’s {v} minus its group average as a JSON list in original order.",
            base
            + f'average = {by}.transform("mean")\nprint((df["{v}"] - average).to_json(orient="values"))\n',
            [value - statistics.mean(grouped[key]) for key, value in rows],
        )
        yield Example(
            "clean",
            f"{prompt} Use pandas. Return the running total of {v} within each {k} in original order as a JSON array on stdout.",
            base + f'print({by}.cumsum().to_json(orient="values"))\n',
            [
                sum(z for s, z in rows[: i + 1] if s == name)
                for i, (name, _) in enumerate(rows)
            ],
        )
        reader = "csv.DictReader(sys.stdin)" if csv_input else "json.load(sys.stdin)"
        loop = (
            "import sys\nimport json\nimport math\n"
            + ("import csv\n" if csv_input else "")
            + "\nvalues = []\n"
            + f"for row in {reader}:\n"
            f'    if not str(row.get("{k}") or "").strip():\n        continue\n'
            f'    try:\n        value = float(row.get("{v}"))\n'
            "    except (ValueError, TypeError):\n        continue\n"
            "    if not math.isfinite(value):\n        continue\n"
        )
        if self.cutoff is not None:
            loop += f"    if value <= {self.cutoff}:\n        continue\n"
        loop += "    values.append(value)\n"
        numbers = [x for _, x in rows]
        for operation, expr, want in [
            ("total", "sum(values)", sum(numbers)),
            (
                "spread",
                "max(values) - min(values)",
                max(numbers) - min(numbers) if numbers else 0,
            ),
            ("number of distinct values", "len(set(values))", len(set(numbers))),
        ]:
            yield Example(
                "stdlib",
                f"{prompt} Using only the standard library, print the {operation} of {v} as JSON, or zero if empty.",
                loop + f"print(json.dumps({expr} if values else 0))\n",
                want,
            )
        if self.cutoff is None:
            # Test the actual chart data, axis labels and image, not just imports.
            for chart, op, fn in [
                ("bar", "sum", sum),
                ("line", "mean", statistics.mean),
            ]:
                draw = (
                    "ax.bar(series.index, series.values)"
                    if chart == "bar"
                    else 'ax.plot(series.index, series.values, marker="o")'
                )
                plot = (
                    "import matplotlib.pyplot as plt\n"
                    + base
                    + f"series = {by}.{op}()\n"
                    + f"fig, ax = plt.subplots()\n{draw}\n"
                    + "if series.empty:\n    ax.set_xticks([])\n"
                    + f'ax.set_xlabel("{k}")\nax.set_ylabel("{v}")\nfig.tight_layout()\nfig.savefig("report.png")\nplt.close(fig)\n'
                )
                yield Example(
                    "plot",
                    f"{prompt} Plot {op} of {v} by {k} in key order using pandas and a Matplotlib {chart} chart. Label axes {k} and {v}. Save report.png.",
                    plot,
                    (chart, k, v, list(grouped), [fn(a) for a in grouped.values()]),
                    "png",
                )


@dataclass(frozen=True)
class Series:
    domain: str
    field: str
    threshold: int

    def inputs(self):
        for values in ([9, 2, 0, 4, 0, 12, 10, 10, 9], [5, 24, 15, 15, 5], [0]):
            yield json.dumps(values), values

    def recipes(self, values):
        v, t = self.field, self.threshold
        prompt = f"For our {self.domain} report I have a nonempty JSON list of daily {v} numbers on stdin. "
        start = f"import json\n\n{v} = json.loads(input())\n"
        operations = [
            ("the total for the period", f"sum({v})", sum(values)),
            ("the average per day", f"sum({v}) / len({v})", statistics.mean(values)),
            (
                "the difference between the peak and the lowest day",
                f"max({v}) - min({v})",
                max(values) - min(values),
            ),
            (
                "the final value minus the initial value",
                f"{v}[-1] - {v}[0]",
                values[-1] - values[0],
            ),
            (
                "the one-based position of the first peak",
                f"{v}.index(max({v})) + 1",
                values.index(max(values)) + 1,
            ),
            (
                "the largest three numbers in descending order, keeping ties and using fewer if necessary",
                f"sorted({v}, reverse=True)[:3]",
                sorted(values, reverse=True)[:3],
            ),
            ("the number of zero days", f"{v}.count(0)", values.count(0)),
            (
                "the number of days that improved over the preceding day",
                f"sum(b > a for a, b in zip({v}, {v}[1:]))",
                len([n for n in range(1, len(values)) if values[n] > values[n - 1]]),
            ),
            (
                "the day-to-day changes, dropping the first day",
                f"[b - a for a, b in zip({v}, {v}[1:])]",
                [values[i] - values[i - 1] for i in range(1, len(values))],
            ),
            (
                "the distinct values in first-seen order",
                f"list(dict.fromkeys({v}))",
                sorted(set(values), key=values.index),
            ),
            (
                "the percentage change from the first value to the last, or null if the first value is zero",
                f"100 * ({v}[-1] - {v}[0]) / {v}[0] if {v}[0] else None",
                100 * (values[-1] / values[0] - 1) if values[0] else None,
            ),
        ]
        for limit in (t, t + 5, t * 2 + 7):
            selected = [n for n in values if n >= limit]
            operations.extend(
                [
                    (
                        f"how many days reached at least {limit}",
                        f"sum(x >= {limit} for x in {v})",
                        len(selected),
                    ),
                    (
                        f"the subtotal on days reaching {limit} or higher",
                        f"sum(x for x in {v} if x >= {limit})",
                        sum(selected),
                    ),
                    (
                        f"the values capped at {limit}, preserving order",
                        f"[min(x, {limit}) for x in {v}]",
                        [n if n < limit else limit for n in values],
                    ),
                ]
            )
        for what, expr, want in operations:
            yield Example(
                "series",
                prompt + f"Print {what} as JSON.",
                start + f"print(json.dumps({expr}))\n",
                want,
            )
        for window in (2, 3, 5, 7):
            query = f"Use pandas to compute a trailing {window}-day moving average. Keep partial windows and print the result as a JSON array."
            code = (
                "import pandas as pd\n"
                + start
                + f'avg = pd.Series({v}).rolling({window}, min_periods=1).mean()\nprint(avg.to_json(orient="values"))\n'
            )
            yield Example(
                "rolling",
                prompt + query,
                code,
                [
                    statistics.mean(values[max(0, i - window) : i])
                    for i in range(1, len(values) + 1)
                ],
            )


@dataclass(frozen=True)
class Calendar:
    domain: str
    field: str

    def inputs(self):
        for records in (
            [
                ("2026-02-01", 10),
                ("bad", 20),
                ("2025-12-31", -3),
                ("2026-02-20", 0),
                ("2026-02-01", 7),
            ],
            [("2024-02-29", 7), ("2024-02-30", 8), ("2025-02-01", 1)],
        ):
            valid = []
            for day, value in records:
                try:
                    date.fromisoformat(day)
                except ValueError:
                    continue
                valid.append((day, value))
            yield (
                "date," + self.field + "\n" + "".join(f"{d},{n}\n" for d, n in records),
                valid,
            )

    def recipes(self, rows):
        v = self.field
        start = (
            "import sys\nimport pandas as pd\n\n"
            "df = pd.read_csv(sys.stdin)\n"
            'df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")\n'
            'df = df.dropna(subset=["date"])\n'
        )
        for fmt, length, label in [
            ("%Y", 4, "year"),
            ("%Y-%m", 7, "month"),
            ("%Y-%m-%d", 10, "day"),
        ]:
            for agg, fn in [
                ("sum", sum),
                ("mean", statistics.mean),
                ("max", max),
                ("count", len),
            ]:
                want = {
                    day[:length]: fn([n for d, n in rows if d[:length] == day[:length]])
                    for day, _ in rows
                }
                prompt = f"Can you summarize {self.domain} using pandas? The CSV on stdin has date (YYYY-MM-DD) and numeric {v}. Drop invalid dates. Print the {agg} of {v} by {label} as a JSON object keyed by {fmt}."
                script = (
                    start
                    + f'period = df["date"].dt.strftime("{fmt}")\ntotals = df.groupby(period)["{v}"].{agg}()\nprint(totals.to_json())\n'
                )
                yield Example("calendar", prompt, script, want)


def tables(schemas, validation=False):
    # Make the computation primary. Only a small slice of the scripts need
    # to parse a file, and none of the validation workflows appear in train.
    for i, (domain, k1, k2, x, y) in enumerate(schemas):
        for script in (False, True):
            for key, feature, target in ((k1, x, y), (k2, y, x)):
                yield Records(domain, key, feature, script, cleaned=(key == k2))
                if key == k1 and (validation or script == (i % 2 == 0)):
                    yield Analytics(domain, key, feature, target, script)
                    yield Learning(domain, feature, target, script)
        if not validation:
            fmt = "CSV" if i % 2 == 0 else "a JSON array of records"
            yield Table(domain, k1, x, fmt, None if i % 3 else 3 + i % 7)
            yield Series(domain, y, 2 + i % 8)
            if i % 3 == 1:
                yield Calendar(domain, y)


def program_shape(code):
    """Ignore variable names and literal values, but retain imported APIs and calls."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            node.value = type(node.value).__name__
        elif isinstance(node, ast.Name):
            node.id = "_"
        elif isinstance(node, ast.arg):
            node.arg = "_"
        elif isinstance(node, ast.FunctionDef):
            node.name = "_"
    return fingerprint(ast.dump(tree))


def equal(actual, expected):
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(equal(actual[k], v) for k, v in expected.items())
        )
    if isinstance(expected, (tuple, list)):
        return (
            isinstance(actual, (tuple, list))
            and len(expected) == len(actual)
            and all(equal(a, b) for a, b in zip(actual, expected, strict=True))
        )
    if type(expected) in (int, float):
        return type(actual) in (int, float) and math.isclose(
            actual, expected, abs_tol=1e-8
        )
    return actual == expected


def check_plot(figure, path, expected):
    kind, xlabel, ylabel, names, values = expected
    (ax,) = figure.axes
    if kind == "bar":
        labels = [t.get_text() for t in ax.get_xticklabels()]
        heights = [float(p.get_height()) for p in ax.patches]
    else:
        (line,) = ax.get_lines()
        labels = [str(value) for value in line.get_xdata()]
        heights = [float(v) for v in line.get_ydata()]
    return (
        path == "report.png"
        and (ax.get_xlabel(), ax.get_ylabel()) == (xlabel, ylabel)
        and labels == names
        and equal(heights, values)
    )


def verify(example, text):
    """Run *only* the fixed, locally authored recipes, never loaded records or model code."""
    buffer = io.StringIO()
    output = example.output
    expected = example.expected
    with (
        patch.object(sys, "stdin", io.StringIO(example.stdin or text)),
        redirect_stdout(buffer),
    ):
        program = compile(
            example.code + example.driver, "<local analyst recipe>", "exec"
        )
        if output == "png":
            from matplotlib.figure import Figure

            saved = []
            original = Figure.savefig

            def capture(figure, path):
                image = io.BytesIO()
                original(figure, image, format="png")
                saved.append(
                    image.getvalue().startswith(b"\x89PNG\r\n\x1a\n")
                    and check_plot(figure, path, expected)
                )

            with patch.object(Figure, "savefig", capture):
                exec(program, {})
            if saved != [True]:
                raise ValueError(f"Incorrect chart: {example.prompt}")
            return
        exec(program, {"__name__": "__main__"})
    actual = buffer.getvalue()
    if output == "csv":
        records = list(csv.reader(io.StringIO(actual)))
        actual = [records[0], *([row[0], *map(float, row[1:])] for row in records[1:])]
    elif output != "text":
        actual = json.loads(actual)
    if not equal(actual, expected) or (
        output == "ranked" and list(actual) != list(expected)
    ):
        raise ValueError(
            f"{example.prompt}: expected {expected!r}, received {actual!r}"
        )


def checked_examples(table, validation=None):
    streams = []
    for text, rows in table.inputs():
        streams.append([(text, ex) for ex in table.recipes(rows)])
    for cases in zip(*streams, strict=True):
        first = cases[0][1]
        if validation is not None and (first.family in HELD_OUT) != validation:
            continue
        for text, ex in cases:
            if (ex.prompt, ex.code, ex.driver) != (
                first.prompt,
                first.code,
                first.driver,
            ):
                raise ValueError("Data-dependent answer")
            verify(ex, text)
        yield first


def expression_hole(code, rng):
    """Remove an expression, not punctuation, imports or the example's CLI wrapper."""
    lines = code.splitlines(keepends=True)
    candidates = []
    for statement in ast.parse(code).body:
        if isinstance(statement, ast.If) and "__name__" in lines[statement.lineno - 1]:
            continue
        for node in ast.walk(statement):
            if not isinstance(
                node, (ast.Call, ast.BinOp, ast.Compare, ast.ListComp, ast.IfExp)
            ):
                continue
            if node.lineno != node.end_lineno:
                continue
            line = lines[node.lineno - 1]
            # AST columns are UTF-8 byte offsets, not character positions.
            before = line.encode()[: node.col_offset].decode()
            expr = line.encode()[node.col_offset : node.end_col_offset].decode()
            if len(expr) < 6 or expr.startswith(
                ("print(", "json.", "input(", "pd.read_csv(")
            ):
                continue
            start = sum(map(len, lines[: node.lineno - 1])) + len(before)
            candidates.append((start, start + len(expr)))
    if not candidates:
        raise ValueError(f"No meaningful expression in {code!r}")
    start, end = rng.choice(candidates)
    return code[:start], code[start:end], code[end:]


def completion(tokenizer, record, rng):
    """Only code and stop tokens are targets. Preserve the full agent input."""
    literal = tokenizer.encode_literal
    code = record["code"]
    mode = record["mode"]
    stop = [tokenizer.EOS_TOKEN_ID]
    if mode == "prompt":
        context = instruction_ids(tokenizer, record["prompt"])
        answer = literal(code) + [tokenizer.special_id("<|im_end|>")]
    elif mode == "prefix":
        first = record["first"]
        context, answer = literal(code[:first]), literal(code[first:])
    elif mode == "infill":
        before, middle, after = expression_hole(code, rng)
        answer = literal(middle)
        context = infill_prompt(
            tokenizer, before, after, max_tokens=CONTEXT - len(answer) - 1
        )
        if context != infill_prompt(tokenizer, before, after):
            raise ValueError("Truncated infill context")
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return context, answer + stop


def build(output, tokenizer):
    import matplotlib

    matplotlib.use("Agg")
    import numpy
    import pandas
    import sklearn

    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "ideas": dict(
            dataset="bigcode/self-oss-instruct-sc2-exec-filter-50k",
            revision="356bb069eee815daa6e23e9a282eeefe1490ad44",
            license="ODC-By",
            original_ids=IDEAS,
            use="Adapted task ideas; local code and test cases only.",
        ),
        "numpy": numpy.__version__,
        "scikit-learn": sklearn.__version__,
        "held_out": sorted(HELD_OUT),
        "objective": "completion_only",
        "pandas": pandas.__version__,
        "matplotlib": matplotlib.__version__,
        "tokenizer": tokenizer.fingerprint,
    }
    seen = set()
    prompts = set()
    training_shapes = set()
    for split, schemas in [("train", TRAIN), ("validation", VALID)]:
        counts = Counter()
        validation = split == "validation"
        shapes = set()
        standard = 0
        executions = 0
        with (output / f"{split}.jsonl").open("x", encoding="utf-8") as out:
            for table in tables(schemas, validation):
                for example in checked_examples(table, validation):
                    shape = program_shape(example.code)
                    if validation and shape in training_shapes:
                        raise ValueError(
                            f"Training template in validation: {example.prompt}"
                        )
                    shapes.add(shape)
                    identity = fingerprint(ast.dump(ast.parse(example.code)))
                    if identity in seen or example.prompt in prompts:
                        raise ValueError(f"Duplicate recipe: {example.prompt}")
                    seen.add(identity)
                    prompts.add(example.prompt)
                    counts[example.topic] += 1
                    executions += sum(1 for _ in table.inputs())
                    standard += example.topic in ("series", "records", "stdlib")
                    for mode in ("prompt", "prefix", "infill"):
                        comment = (
                            "" if mode == "prompt" else "# " + example.prompt + "\n"
                        )
                        record = dict(
                            id=identity,
                            topic=example.topic,
                            family=example.family or example.topic,
                            mode=mode,
                            prompt=example.prompt,
                            code=comment + example.code,
                            first=len(comment),
                        )
                        print(json.dumps(record, ensure_ascii=False), file=out)
        if not validation:
            training_shapes = shapes
        manifest[split + "_standard_library"] = standard
        manifest[split + "_fixture_executions"] = executions
        manifest[split + "_shapes"] = len(shapes)
        manifest[split] = counts
        print(split, counts, flush=True)
    (output / "source.json").write_text(json.dumps(manifest, indent=2) + "\n")
    encode(output, tokenizer, completion=completion)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    build(args.output_dir, HFTokenizer(str(args.tokenizer)))


if __name__ == "__main__":
    main()
