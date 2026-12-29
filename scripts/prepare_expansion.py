#!/usr/bin/env python3
"""Prepare new, screened Python examples. Never execute downloaded Python or tests."""

import argparse
import ast
import json
import random
import re
import sys
from collections import Counter
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.data.token_dataset import (
    TokenFileWriter,
    write_meta,
    write_window_starts,
)
from language_model.tokenizer_hf import HFTokenizer
from scripts.download_python_data import sha256
from scripts.prepare_analyst import completion
from scripts.prepare_python import (
    CONTEXT,
    REVISION,
    SOURCE,
    accepted,
    encode_example,
    fingerprint,
)

ALLOWED = frozenset(
    "bisect calendar collections copy csv dataclasses datetime decimal enum fractions functools heapq itertools json math operator re statistics string textwrap time typing unicodedata zoneinfo".split()
)
EXCLUDE = re.compile(
    r"(?i)\b(?:malware|payload|passwords?|credentials?|exploit|decrypt|decryption|encrypt|cryptography|cryptographic|hacking|rsa|cipher|elliptic curve|hash collision|genome|genes?|dna|rna|protein|pathogens?|virus|drug|diagnos\w*|clinical|medical|nucleotide|vulnerabilit\w*|network security|humaneval|mbpp|ds-1000|leetcode)\b"
    r"|https?://|[\w.+-]+@[\w.-]+\.[a-z]{2,}|-----BEGIN|[\x00-\x08\u202a-\u202e\u2066-\u2069]"
)
UNSAFE = frozenset(
    "globals locals open compile print input exec eval delattr setattr getattr vars help dir quit exit sleep NotImplemented".split()
)
ANALYTICS = re.compile(
    r"(?i)\b(?:transactions?|customers?|revenue|salaries|salary|invoices?|monthly|quarterly|inventory|expenses?|profit|receipts?|sales|shipments?|purchases?|discounts?|visitors?|refunds?|churn|conversion rate|moving average|standard deviation|percentiles?|correlation|quantiles?|outliers?|histogram|group by|missing values?|time series|rolling average|data cleaning|tabular|aggregat(?:e|ion|ing)|datasets?|summari[sz]e|employees?|bookings?|temperatures?|attendance|financial|budgets?|pricing|advertising|subscribers?|store orders|mean squared error|median|variance|statistical|retention|payslips?)\b"
)


def instruction_key(text):
    return fingerprint(" ".join(text.casefold().split()))


def shape(tree):
    """Group renamings and changed constants, ignoring comments and docstrings."""
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.FunctionDef))
            and ast.get_docstring(node, clean=False) is not None
        ):
            node.body = node.body[1:]
        if isinstance(node, ast.FunctionDef):
            node.name = "_"
        elif isinstance(node, ast.arg):
            node.arg = "_"
        elif isinstance(node, ast.Name):
            node.id = "_"
        elif isinstance(node, ast.Constant):
            node.value = type(node.value).__name__
    return fingerprint(ast.dump(tree))


class Screen:
    def __init__(self):
        self.prompts = set()
        self.shapes = set()
        self.excluded = {}

    def reserve(self, path):
        """Protect prior splits and quizzes before accepting any new records."""
        with path.open(encoding="utf-8") as f:
            if path.suffix == ".jsonl":
                for row in map(json.loads, f):
                    if "group" not in row and row.get("mode", "prompt") != "prompt":
                        continue
                    prompt = row["prompt"].split(
                        "\nWrite a single Python script. Read a JSON array of positional arguments"
                    )[0]
                    self.prompts.add(instruction_key(prompt))
                    tree = ast.parse(row["code"])
                    if prompt != row["prompt"] and isinstance(tree.body[-1], ast.If):
                        tree.body.pop()
                    self.shapes.add(shape(tree))
            else:
                for row in json.load(f):
                    self.prompts.add(instruction_key(row["prompt"]))
                    self.shapes.add(
                        shape(ast.parse(row["prefix"] + row["middle"] + row["suffix"]))
                    )
        self.excluded[str(path)] = sha256(path)


def comparison_count(row, name):
    """Count distinct calls actually compared by the recorded passing tests."""
    calls = set()
    try:
        tests = json.loads(row["unit_tests"])
        if not isinstance(tests, list) or len(tests) != len(
            json.loads(row["tests_execution_status"])
        ):
            return 0
        for test in tests:
            if (
                not isinstance(test, str)
                or len(test) > 3000
                or name not in test
                or "assert" not in test
            ):
                continue
            module = ast.parse(test.strip())
            for node in module.body:
                if not isinstance(node, ast.Assert) or not isinstance(
                    node.test, ast.Compare
                ):
                    continue
                call = node.test.left
                if (
                    not isinstance(call, ast.Call)
                    or not isinstance(call.func, ast.Name)
                    or call.func.id != name
                ):
                    continue
                if len(node.test.ops) != 1 or not isinstance(
                    node.test.ops[0], (ast.Eq, ast.Is)
                ):
                    continue
                try:
                    ast.literal_eval(node.test.comparators[0])
                    for arg in [*call.args, *(kw.value for kw in call.keywords)]:
                        ast.literal_eval(arg)
                except (ValueError, TypeError):
                    continue
                calls.add(ast.dump(call))
    except (TypeError, ValueError, SyntaxError, RecursionError):
        return 0
    return len(calls)


def candidate(row, counts):
    result = accepted(row)
    if not result:
        counts["source_filter"] += 1
        return None
    prompt, code, tree = result
    if (
        EXCLUDE.search(prompt + "\n" + code)
        or "__" in code
        or re.search(r"(?i)\b(?:stdin|stdout|standard input|standard output)\b", prompt)
    ):
        counts["content_filter"] += 1
        return None
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    # Discard demonstration statements, never imports or required helpers.
    if len(funcs) == 1 and tree.body[-1] is not funcs[0]:
        tail = tree.body[tree.body.index(funcs[0]) + 1 :]
        if all(
            isinstance(n, ast.Expr)
            and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Name)
            and n.value.func.id == "print"
            for n in tail
        ):
            tree.body = tree.body[: -len(tail)]
            code = "\n".join(code.split("\n")[: funcs[0].end_lineno]) + "\n"
    if (
        len(funcs) != 1
        or not all(
            isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))
            for n in tree.body
        )
        or funcs[0].decorator_list
        or funcs[0].name.startswith("_")
        or not funcs[0].args.args
    ):
        counts["not_single_function"] += 1
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in UNSAFE:
            counts["content_filter"] += 1
            return None
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        if any(n.split(".")[0] not in ALLOWED for n in names) or any(
            a.name == "*" for a in node.names
        ):
            counts["imports"] += 1
            return None
    tests = comparison_count(row, funcs[0].name)
    if tests < 5:
        counts["insufficient_comparisons"] += 1
        return None
    return dict(
        id=row["id"],
        prompt=prompt,
        code=code,
        group=shape(tree),
        checks=tests,
        topic="analytics" if ANALYTICS.search(prompt) else "python",
    )


def python_rows(paths, counts):
    import pyarrow.parquet as pq

    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=128,
            use_threads=False,
            columns=[
                "id",
                "input",
                "output",
                "average_test_score",
                "tests_execution_status",
                "llm_judgement",
                "unit_tests",
            ],
        ):
            for row in batch.to_pylist():
                counts["read"] += 1
                result = candidate(row, counts)
                if result is not None:
                    yield result
        print(path.name, dict(counts), flush=True)


def encode_record(tok, record, masked):
    """One mode per program. Keep the complete answer and real stop token."""
    rng = random.Random(fingerprint(record["code"]))
    mode = rng.choice(["prompt", "prompt", "prompt", "prefix", "infill"])
    if not masked:
        kind, ids = encode_example(tok, record, mode, rng)
        if kind != mode or len(ids) > CONTEXT:
            return None
        if kind == "infill":
            middle = ids.index(tok.special_id("<|fim_middle|>"))
            if not any(c.isalnum() for c in tok.decode(ids[middle + 1 : -1])):
                return None
        return kind, ids, 0
    header = (
        "" if mode == "prompt" else "# " + " ".join(record["prompt"].split()) + "\n"
    )
    item = dict(record, mode=mode, code=header + record["code"], first=len(header))
    try:
        context, answer = completion(tok, item, rng)
    except ValueError:
        return None
    if len(context) + len(answer) > CONTEXT:
        return None
    return mode, context + answer, len(context)


class Split:
    def __init__(self, stack, dest, split, tok, masked):
        self.counts = Counter()
        self.offsets = []
        name = "train" if split == "train" else "validation"
        self.text = stack.enter_context(
            (dest / (name + ".jsonl")).open("x", encoding="utf-8")
        )
        root = dest / "tokens"
        self.writer = stack.enter_context(
            TokenFileWriter(root / (split + ".bin"), tok.vocab_size)
        )
        self.mask = (
            stack.enter_context((root / (split + ".mask")).open("xb"))
            if masked
            else None
        )

    def add(self, row, encoded):
        mode, ids, start = encoded
        self.offsets.append(self.writer.count)
        self.writer.write(ids)
        if self.mask:
            self.mask.write(bytes(start) + b"\x01" * (len(ids) - start))
        self.counts[mode] += 1
        self.counts["targets"] += len(ids) - start
        print(json.dumps(dict(row, mode=mode), ensure_ascii=False), file=self.text)


def shuffled(rows):
    rng = random.Random(173)
    stream = iter(rows)
    while batch := list(islice(stream, 2048)):
        rng.shuffle(batch)
        yield from batch


def pack(output, tok, rows, screen, counts, topics, manifest, shape_limit=1):
    output.mkdir(parents=True, exist_ok=False)
    groups = Counter()
    unique = set()
    with ExitStack() as stack:
        splits = {}
        for topic in topics:
            dest = output / topic
            (dest / "tokens").mkdir(parents=True)
            splits[topic] = {
                s: Split(stack, dest, s, tok, topic != "python")
                for s in ("train", "val")
            }
        for row in shuffled(rows):
            instruction = instruction_key(row["prompt"])
            group = row["group"]
            code = fingerprint(row["code"])
            if (
                instruction in screen.prompts
                or group in screen.shapes
                or code in unique
                or groups[group] >= shape_limit
            ):
                counts["duplicate_or_held_out"] += 1
                continue
            topic = row["topic"]
            encoded = encode_record(tok, row, topic != "python")
            if encoded is None:
                counts["invalid_completion"] += 1
                continue
            split = "val" if int(group[:8], 16) % 20 == 0 else "train"
            splits[topic][split].add(row, encoded)
            groups[group] += 1
            screen.prompts.add(instruction)
            unique.add(code)
            counts[topic + "_" + split] += 1
    manifest.update(
        tokenizer=tok.fingerprint,
        excluded=screen.excluded,
        counts=counts,
        shapes=len(groups),
        splits={},
    )
    for topic, files in splits.items():
        folder = output / topic / "tokens"
        lengths = {s: f.writer.count for s, f in files.items()}
        if any(n <= CONTEXT for n in lengths.values()):
            raise ValueError(f"Not enough tokens in {topic}: {lengths}")
        for s, f in files.items():
            write_window_starts(folder, s, f.offsets)
        write_meta(
            folder,
            tok.vocab_size,
            lengths,
            tok.fingerprint,
            {s: len(f.offsets) for s, f in files.items()},
            target_mask=topic != "python",
        )
        manifest["splits"][topic] = {
            s: dict(f.counts, tokens=f.writer.count) for s, f in files.items()
        }
    manifest["hashes"] = {
        str(p.relative_to(output)): sha256(p)
        for p in sorted(output.rglob("*"))
        if p.is_file()
    }
    (output / "source.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(manifest["splits"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--exclude",
        type=Path,
        nargs="+",
        required=True,
        help="Earlier JSONL splits and held-out question keys",
    )
    parser.add_argument("--end", type=int, default=50)
    args = parser.parse_args()
    if not 3 <= args.end <= 50:
        parser.error("Use shards 2 through end (exclusive), at most 50")
    tok = HFTokenizer(str(args.tokenizer))
    screen = Screen()
    for path in args.exclude:
        screen.reserve(path)
    paths = [
        args.source_dir / f"train-{i:05}-of-00050.parquet" for i in range(2, args.end)
    ]
    manifest = dict(
        source=SOURCE,
        revision=REVISION,
        license="CC-BY-4.0",
        verification="Upstream pass labels; never executed locally",
        files={p.name: sha256(p) for p in paths},
    )
    counts = Counter()
    pack(
        args.output_dir,
        tok,
        python_rows(paths, counts),
        screen,
        counts,
        ("python", "analytics"),
        manifest,
    )


if __name__ == "__main__":
    main()
