"""Build the tmd1-2b v1.1 single-file Python continuation course."""

import argparse
import json
import random
import sys
from collections import Counter
from itertools import product
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.tokenizer_hf import HFTokenizer
from scripts import prepare_conversation as conversation
from scripts.download_python_data import sha256
from scripts.prepare_practice import SEED
from scripts.prepare_python import instruction_ids

CONTEXT = 4096
OUTPUT = 2048
TOKENIZER = "9e45957d99fb7b65"
FIELDS = ("amount", "minutes", "units", "price", "revenue")
GROUPS = ("store", "team", "region", "category")
METRICS = {
    "total": "math.fsum(values)",
    "average": "statistics.mean(values)",
    "median": "statistics.median(values)",
    "range": "max(values) - min(values)",
}

# The targets below are authored Python source, not model completions. The
# placeholders are filled only with the closed vocabulary above.
APPLICATION = """import argparse
import csv
import io
import unittest
import json
import math
import statistics
import sys
from collections import defaultdict


def read_rows(stream):
@reader@


def parse_row(row):
    if not isinstance(row, dict):
        raise ValueError("expected a record")
    label = row.get("@group@")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("missing @group@")
    raw = row.get("@field@")
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ValueError("invalid @field@")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("non-finite @field@")
    return label.strip(), value


def summarize(values):
    return {
        "count": len(values),
        "@metric@": @expression@,
    }


def report(rows, minimum, strict):
    buckets = defaultdict(list)
    skipped = 0
    for number, row in enumerate(rows, 1):
        try:
            label, value = parse_row(row)
        except (ValueError, OverflowError) as exc:
            if strict:
                raise ValueError(f"record {number}: {exc}") from exc
            skipped += 1
            continue
        if minimum is None or value >= minimum:
            buckets[label].append(value)
    return {
        "skipped": skipped,
        "groups": {key: summarize(buckets[key]) for key in sorted(buckets)},
    }


def write_report(result, output_format, stream):
    if output_format == "json":
        print(json.dumps(result, allow_nan=False), file=stream)
        return
    writer = csv.writer(stream)
    writer.writerow(["@group@", "count", "@metric@"])
    for key, stats in result["groups"].items():
        if not math.isfinite(stats["@metric@"]):
            raise ValueError("non-finite result")
        writer.writerow([key, stats["count"], stats["@metric@"]])


class ReportTests(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(report([], None, True), {"groups": {}, "skipped": 0})

    def test_clean_and_filter(self):
        rows = [
            {"@group@": " b ", "@field@": "4"},
            {"@group@": "a", "@field@": 7},
            {"@group@": "b", "@field@": 10},
            {"@group@": "c", "@field@": -1},
            {"@group@": "", "@field@": 12},
            {"@group@": "z", "@field@": True},
            {"@group@": "c", "@field@": "NaN"},
        ]
        result = report(rows, 4, False)
        self.assertEqual(result["skipped"], 3)
        self.assertEqual(list(result["groups"]), ["a", "b"])
        self.assertEqual(result["groups"]["b"], {"count": 2, "@metric@": @expected@})

    def test_strict(self):
        with self.assertRaisesRegex(ValueError, "record 2"):
            report([{"@group@": "test", "@field@": 0}, {}], None, True)

    def test_output(self):
        result = report([{"@group@": "one", "@field@": 2}], None, True)
        stream = io.StringIO()
        write_report(result, "json", stream)
        self.assertEqual(json.loads(stream.getvalue()), result)
        stream = io.StringIO()
        write_report(result, "csv", stream)
        stream.seek(0)
        records = list(csv.reader(stream))
        self.assertEqual(records[0], ["@group@", "count", "@metric@"])
        self.assertEqual(records[1][:2], ["one", "1"])


def main():
    parser = argparse.ArgumentParser(description="@metric@ @field@ by @group@")
    parser.add_argument("path", nargs="?", default="-", help="@format@ file or - for stdin")
    parser.add_argument("--minimum", type=float, help="inclusive lower bound")
    parser.add_argument("--strict", action="store_true", help="fail on invalid rows")
    parser.add_argument("--format", choices=("json", "csv"), default="json")
    parser.add_argument("--self-test", action="store_true", help="run the embedded tests")
    args = parser.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(ReportTests)
        run = unittest.TextTestRunner().run(suite)
        return 0 if run.wasSuccessful() else 1
    if args.minimum is not None and not math.isfinite(args.minimum):
        parser.error("--minimum must be finite")
    try:
        if args.path == "-":
            result = report(read_rows(sys.stdin), args.minimum, args.strict)
        else:
            with open(args.path, encoding="utf-8", newline="") as stream:
                result = report(read_rows(stream), args.minimum, args.strict)
        write_report(result, args.format, sys.stdout)
        return 0
    except (ValueError, OverflowError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
"""

READERS = {
    "CSV": """    rows = csv.DictReader(stream, strict=True)
    if not {"@group@", "@field@"}.issubset(rows.fieldnames or []):
        raise ValueError("missing required columns")
    return rows""",
    "JSON": """    rows = json.load(stream)
    if not isinstance(rows, list):
        raise ValueError("expected an array")
    return rows""",
}


def application(fmt, group, field, metric):
    source = APPLICATION.replace("@reader@", READERS[fmt])
    for name, value in (
        ("format", fmt),
        ("group", group),
        ("field", field),
        ("metric", metric),
        ("expression", METRICS[metric]),
    ):
        source = source.replace(f"@{name}@", value)
    return source.replace(
        "@expected@", str({"total": 14, "average": 7, "median": 7, "range": 6}[metric])
    )


def example(fmt, group, field, metric, style):
    starts = (
        "Write a complete Python command-line application.",
        "I need a single Python file I can run from a terminal.",
        "Build a small reporting CLI in Python.",
        "Please implement a standalone Python report, including main().",
    )
    layout = "with headers" if fmt == "CSV" else "array of objects"
    prompt = (
        f"{starts[style]} Group by {group} and compute count and {metric} of {field}. "
        f"Read {fmt} {layout} from an optional UTF-8 file path or stdin (-). "
        f"Trim {group} strings and accept finite numbers or numeric strings for {field}. "
        "Skip and count invalid rows (including blank groups and booleans). "
        "Support --strict to stop on invalid rows and --minimum for an inclusive finite filter. "
        "Filtered rows are not skipped errors. Print JSON with keys skipped and groups. "
        f"Map each group name in sorted order to count and {metric}. "
        f"Support --format json (default) or csv (just the columns {group},count,{metric}). "
        "Include unittest cases in the same file. Run them with --self-test instead of reading input. "
        "Report errors to stderr and exit 2. Use only the standard library. Return only code."
    )
    return dict(
        request=dict(mode="prompt", prompt=prompt),
        answer=application(fmt, group, field, metric),
        kind="application",
    )


def add_sample(row, tok, fmt, group, field):
    # Include real input records in some briefs. Never crop a program, a JSON
    # value or the initial requirements to make an example fit the budget.
    request = row["request"]
    prefix = request["prompt"] + "\nHere is sample input. Do not hard-code it:\n"
    lines = []
    for i in range(520):
        label = ("east", "west", "north")[i % 3]
        value = (i * 37 % 163) - 53
        if fmt == "CSV":
            lines.append(f"{label},{value}")
        else:
            lines.append(json.dumps({group: label, field: value}))

    def render(count):
        if fmt == "CSV":
            return prefix + f"{group},{field}\n" + "\n".join(lines[:count])
        return prefix + "[" + ",\n".join(lines[:count]) + "]"

    lo, hi = 0, len(lines) + 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if len(instruction_ids(tok, render(mid))) <= CONTEXT - OUTPUT:
            lo = mid
        else:
            hi = mid
    request["prompt"] = render(lo)


def short_script(field, metric):
    prompt = (
        f"Write a complete Python script to compute the {metric} of {field} from "
        "a JSON array of records on stdin. Ignore missing values, booleans, "
        "strings and non-finite values. Print a single JSON number, or null "
        "if nothing is usable. Use a main function. No markdown."
    )
    answer = f'''import json
import math
import statistics
import sys


def main():
    values = []
    for row in json.load(sys.stdin):
        if not isinstance(row, dict):
            continue
        value = row.get("{field}")
        if type(value) in (float, int) and math.isfinite(value):
            values.append(value)
    result = {METRICS[metric]} if values else None
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
'''
    return dict(
        request=dict(mode="prompt", prompt=prompt), answer=answer, kind="script"
    )


def build(tokenizer, output):
    tok = HFTokenizer(tokenizer)
    tok.check_fingerprint(TOKENIZER, "v1.1")
    rng = random.Random(SEED)
    rows = {"train": [], "validation": []}
    for field, metric in product(FIELDS, METRICS):
        held = (FIELDS.index(field) + list(METRICS).index(metric)) % 5 == 0
        rows["validation" if held else "train"].append(short_script(field, metric))
    for fmt, group, field, metric in product(READERS, GROUPS, FIELDS, METRICS):
        # Hold out combinations, not just different wording of identical programs.
        held = (
            GROUPS.index(group) + FIELDS.index(field) + list(METRICS).index(metric)
        ) % 8 == 0
        row = example(fmt, group, field, metric, rng.randrange(4))
        if (GROUPS.index(group) + FIELDS.index(field) + (fmt == "CSV")) % 4 == 0:
            add_sample(row, tok, fmt, group, field)
        compile(row["answer"], "report.py", "exec")
        rows["validation" if held else "train"].append(row)
    # Keep short requests in the mix, but do not let them dominate training.
    replay = conversation.generate(rng, 1, set(), set())
    rng.shuffle(replay)
    rows["train"].extend(replay[:160])
    rows["validation"].extend(replay[160:184])
    manifest = dict(
        tokenizer=tok.fingerprint,
        seed=SEED,
        context=CONTEXT,
        max_new_tokens=OUTPUT,
        splits={},
    )
    output.mkdir(parents=True, exist_ok=False)
    for split, items in rows.items():
        rng.shuffle(items)
        sizes = []
        path = output / (split + ".jsonl")
        with path.open("x", encoding="utf-8") as stream:
            for row in items:
                prompt = len(instruction_ids(tok, row["request"]["prompt"]))
                answer = len(tok.encode_literal(row["answer"])) + 1
                if prompt > CONTEXT - OUTPUT or answer > OUTPUT:
                    raise ValueError("Request or complete target exceeds v1.1 budget")
                sizes.append(prompt + answer)
                print(json.dumps(row), file=stream)
        manifest["splits"][split] = dict(
            sha256=sha256(path),
            counts=dict(Counter(r["kind"] for r in items)),
            positions=sum(sizes),
            long=sum(n > 1024 for n in sizes),
            longest=max(sizes),
        )
    (output / "source.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))
