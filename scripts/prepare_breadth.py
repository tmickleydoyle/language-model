#!/usr/bin/env python3
"""Interleave checked data-cleaning grids with text, collections and reports."""

import argparse
import itertools
import json
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.tokenizer_hf import HFTokenizer
from scripts.analytics_tasks import Example
from scripts.distill_analyst import write_json
from scripts.download_python_data import sha256
from scripts.prepare_analyst import verify
from scripts.prepare_local_teacher import collect
from scripts.prepare_local_teacher import names as teacher_names
from scripts.prepare_practice import SEED, requests


def exercises():
    # Each tuple includes four hand-worked examples, including empty inputs.
    rows = [[5, 0, -2, 5, 4], [], [-3, -1], [0, 2, 6]]
    for names, formula, ys in [
        (
            (
                "even entries in order",
                "even numbers, keeping duplicates",
                "list of values divisible by 2",
            ),
            "[v for v in x if v % 2 == 0]",
            [[0, -2, 4], [], [], [0, 2, 6]],
        ),
        (
            (
                "odd entries in order",
                "odd integers, retaining duplicates",
                "numbers not divisible by two in order",
            ),
            "[v for v in x if v % 2]",
            [[5, 5], [], [-3, -1], []],
        ),
        (
            ("arithmetic total", "sum of all the numbers", "total of the entries"),
            "sum(x)",
            [12, 0, -4, 8],
        ),
        (
            (
                "list of squares in order",
                "square of every item as a list",
                "squared numbers in the same order",
            ),
            "[v*v for v in x]",
            [[25, 0, 4, 25, 16], [], [9, 1], [0, 4, 36]],
        ),
        (
            (
                "sum of the squares",
                "sum of every item squared",
                "total after squaring each entry",
            ),
            "sum(v*v for v in x)",
            [70, 0, 10, 40],
        ),
        (
            (
                "negative values in order",
                "list of entries below zero",
                "strictly negative numbers, retaining order",
            ),
            "[v for v in x if v < 0]",
            [[-2], [], [-3, -1], []],
        ),
        (
            (
                "entries in reverse order",
                "list from last to first",
                "reversed copy of the input",
            ),
            "x[::-1]",
            [[4, 5, -2, 0, 5], [], [-1, -3], [6, 2, 0]],
        ),
        (
            (
                "sum of negative entries",
                "total of negative values with signs preserved",
                "sum of all entries below 0",
            ),
            "sum(v for v in x if v < 0)",
            [-2, 0, -4, 0],
        ),
        (
            (
                "first value or None if empty",
                "first item, defaulting to None",
                "leftmost entry or None for no items",
            ),
            "x[0] if x else None",
            [5, None, -3, 0],
        ),
        (
            (
                "last value or None if empty",
                "last item, defaulting to None",
                "rightmost entry or None for no items",
            ),
            "x[-1] if x else None",
            [4, None, -1, 6],
        ),
        (
            (
                "sorted list of unique integers",
                "distinct values in increasing order",
                "ascending list without duplicates",
            ),
            "sorted(set(x))",
            [[-2, 0, 4, 5], [], [-3, -1], [0, 2, 6]],
        ),
        (
            (
                "number of even entries",
                "count of even numbers",
                "number of entries divisible by two",
            ),
            "sum(v % 2 == 0 for v in x)",
            [3, 0, 0, 3],
        ),
        (
            (
                "list of absolute values in order",
                "magnitudes in the original order",
                "list with negative signs removed",
            ),
            "[abs(v) for v in x]",
            [[5, 0, 2, 5, 4], [], [3, 1], [0, 2, 6]],
        ),
        (
            (
                "list of nonzero entries in order",
                "input without zeros as a list",
                "list after removing zeros",
            ),
            "[v for v in x if v != 0]",
            [[5, -2, 5, 4], [], [-3, -1], [2, 6]],
        ),
        (
            (
                "list of values doubled in order",
                "result of multiplying each integer by two in order",
                "list where each value is twice the original",
            ),
            "[v*2 for v in x]",
            [[10, 0, -4, 10, 8], [], [-6, -2], [0, 4, 12]],
        ),
    ]:
        yield (
            names[0],
            "a list of integers",
            names,
            formula,
            list(zip(rows, ys, strict=True)),
        )
    texts = [" A  Bb ", "", "Cat 5!", "Zz z"]
    for names, formula, ys in [
        (
            (
                "lowercase version",
                "text converted to lowercase",
                "string in lower case",
            ),
            "x.lower()",
            [" a  bb ", "", "cat 5!", "zz z"],
        ),
        (
            (
                "uppercase version",
                "text converted to uppercase",
                "string in upper case",
            ),
            "x.upper()",
            [" A  BB ", "", "CAT 5!", "ZZ Z"],
        ),
        (
            (
                "text with whitespace trimmed from both ends",
                "string without outer whitespace",
                "trimmed text, retaining internal spacing",
            ),
            "x.strip()",
            ["A  Bb", "", "Cat 5!", "Zz z"],
        ),
        (
            (
                "list of whitespace-separated words",
                "list of tokens split on whitespace",
                "words as a list, omitting empty tokens",
            ),
            "x.split()",
            [["A", "Bb"], [], ["Cat", "5!"], ["Zz", "z"]],
        ),
        (
            (
                "length in characters",
                "character count",
                "number of characters including whitespace",
            ),
            "len(x)",
            [7, 0, 6, 4],
        ),
        (
            (
                "number of uppercase letters",
                "count of capital letters",
                "count of characters in upper case",
            ),
            "sum(v.isupper() for v in x)",
            [2, 0, 1, 1],
        ),
        (
            (
                "number of digits",
                "count of numeric digit characters",
                "count of digits in the text",
            ),
            "sum(v.isdigit() for v in x)",
            [0, 0, 1, 0],
        ),
        (
            (
                "text with just its letters",
                "string without nonalphabetic characters",
                "letters joined in order without punctuation or spaces",
            ),
            "''.join(v for v in x if v.isalpha())",
            ["ABb", "", "Cat", "Zzz"],
        ),
        (
            (
                "text in reverse",
                "reversed string",
                "characters in reverse order as a string",
            ),
            "x[::-1]",
            [" bB  A ", "", "!5 taC", "z zZ"],
        ),
    ]:
        yield names[0], "a string", names, formula, list(zip(texts, ys, strict=True))
    batches = [["car", "aa", "car", "bed"], [], [" a ", "A", " "], [""]]
    for names, formula, ys in [
        (
            (
                "list of string lengths",
                "length of each string as a list in order",
                "list of character counts in input order",
            ),
            "[len(v) for v in x]",
            [[3, 2, 3, 3], [], [3, 1, 1], [0]],
        ),
        (
            (
                "list with each string in upper case",
                "uppercase strings in order",
                "list of strings converted to uppercase",
            ),
            "[v.upper() for v in x]",
            [["CAR", "AA", "CAR", "BED"], [], [" A ", "A", " "], [""]],
        ),
        (
            (
                "list of individually trimmed strings",
                "strings with whitespace stripped from both ends of each, retaining order",
                "list with outer spaces removed from each string",
            ),
            "[v.strip() for v in x]",
            [["car", "aa", "car", "bed"], [], ["a", "A", ""], [""]],
        ),
        (
            (
                "total character count",
                "sum of string lengths",
                "number of characters in all the strings combined",
            ),
            "sum(len(v) for v in x)",
            [11, 0, 5, 0],
        ),
        (
            (
                "strings joined by commas",
                "comma-separated string without extra spaces",
                "single string with commas between items",
            ),
            "','.join(x)",
            ["car,aa,car,bed", "", " a ,A, ", ""],
        ),
    ]:
        yield (
            names[0],
            "a list of strings",
            names,
            formula,
            list(zip(batches, ys, strict=True)),
        )
    maps = [{"ship": 4, "confirm": 0}, {}, {"Mon": -1}, {"a": 3, "b": 7}]
    for names, formula, ys in [
        (
            (
                "sum of the values",
                "total across all dictionary values",
                "combined value for every key",
            ),
            "sum(x.values())",
            [4, 0, -1, 10],
        ),
        (
            (
                "keys as a list in insertion order",
                "list of keys preserving order",
                "key list in the original order",
            ),
            "list(x)",
            [["ship", "confirm"], [], ["Mon"], ["a", "b"]],
        ),
        (
            (
                "values as a list in insertion order",
                "list of values preserving order",
                "value list in the original order",
            ),
            "list(x.values())",
            [[4, 0], [], [-1], [3, 7]],
        ),
        (
            (
                "alphabetically sorted list of keys",
                "keys sorted into an ascending list",
                "key list in lexicographic order",
            ),
            "sorted(x)",
            [["confirm", "ship"], [], ["Mon"], ["a", "b"]],
        ),
        (
            (
                "dictionary with each value doubled",
                "new dictionary multiplying the values by two",
                "same keys in a new dictionary where values are twice the original",
            ),
            "{k:v*2 for k,v in x.items()}",
            [{"ship": 8, "confirm": 0}, {}, {"Mon": -2}, {"a": 6, "b": 14}],
        ),
    ]:
        yield (
            names[0],
            "a dictionary mapping strings to integers",
            names,
            formula,
            list(zip(maps, ys, strict=True)),
        )
    for words, expr, ys in [
        (
            (
                "largest value or None when empty",
                "maximum dictionary value, default None",
                "highest mapped number or None if empty",
            ),
            "max(x.values(), default=None)",
            [4, None, -1, 7],
        ),
        (
            ("number of keys", "dictionary size", "count of entries"),
            "len(x)",
            [2, 0, 1, 2],
        ),
        (
            (
                "list of keys with positive values",
                "keys having values above zero in insertion order",
                "keys mapping to positive integers as an ordered list",
            ),
            "[k for k,v in x.items() if v > 0]",
            [["ship"], [], [], ["a", "b"]],
        ),
        (
            (
                "minimum value or None when empty",
                "smallest dictionary value, default None",
                "lowest mapped number or None if empty",
            ),
            "min(x.values(), default=None)",
            [0, None, -1, 3],
        ),
    ]:
        yield (
            words[0],
            "a dictionary mapping strings to integers",
            words,
            expr,
            list(zip(maps, ys, strict=True)),
        )
    for words, expr, ys in [
        (
            (
                "nonempty strings in order",
                "list after dropping empty strings only",
                "list of strings with at least one character",
            ),
            "[v for v in x if v]",
            [["car", "aa", "car", "bed"], [], [" a ", "A", " "], []],
        ),
        (
            (
                "lowercase strings in order",
                "list converted to lower case",
                "list with every item lowercased",
            ),
            "[v.lower() for v in x]",
            [["car", "aa", "car", "bed"], [], [" a ", "a", " "], [""]],
        ),
        (
            (
                "list of unique strings in first seen order",
                "deduplicated list preserving order",
                "strings as a list without repetitions in original order",
            ),
            "list(dict.fromkeys(x))",
            [["car", "aa", "bed"], [], [" a ", "A", " "], [""]],
        ),
        (
            (
                "list sorted lexicographically",
                "strings as a sorted list",
                "list sorted alphabetically with duplicates",
            ),
            "sorted(x)",
            [["aa", "bed", "car", "car"], [], [" ", " a ", "A"], [""]],
        ),
    ]:
        yield (
            words[0],
            "a list of strings",
            words,
            expr,
            list(zip(batches, ys, strict=True)),
        )
    for words, expr, ys in [
        (
            (
                "text with whitespace runs collapsed to one space and ends trimmed",
                "words joined with single spaces",
                "text with normalized whitespace, no surrounding spaces",
            ),
            "' '.join(x.split())",
            ["A Bb", "", "Cat 5!", "Zz z"],
        ),
        (
            (
                "number of whitespace-delimited words",
                "word count",
                "count of words separated by whitespace",
            ),
            "len(x.split())",
            [2, 0, 2, 2],
        ),
        (
            (
                "text after removing whitespace",
                "input without any whitespace",
                "string with whitespace deleted",
            ),
            "''.join(x.split())",
            ["ABb", "", "Cat5!", "Zzz"],
        ),
        (
            (
                "characters sorted ascending as a list",
                "sorted list of characters",
                "list of characters ordered lexicographically",
            ),
            "sorted(x)",
            [list("    ABb"), [], list(" !5Cat"), list(" Zzz")],
        ),
    ]:
        yield words[0], "a string", words, expr, list(zip(texts, ys, strict=True))
    examples = [[[1, 2], [], [3, 2]], [], [[-1], [-1]], [[0, 3], [6], []]]
    for words, expr, ys in [
        (
            (
                "flattened list in order",
                "numbers as one list in input order",
                "flat list concatenating all inner lists",
            ),
            "[n for row in x for n in row]",
            [[1, 2, 3, 2], [], [-1, -1], [0, 3, 6]],
        ),
        (
            (
                "lengths of the inner lists in order",
                "list of sizes of each sublist",
                "number of elements per row as a list",
            ),
            "[len(row) for row in x]",
            [[2, 0, 2], [], [1, 1], [2, 1, 0]],
        ),
        (
            (
                "list of sums of the inner lists",
                "total for each sublist as a list",
                "list of row sums",
            ),
            "[sum(row) for row in x]",
            [[3, 0, 5], [], [-1, -1], [3, 6, 0]],
        ),
        (
            (
                "sum of every number across the lists",
                "grand total of all entries",
                "combined sum of all sublists",
            ),
            "sum(map(sum,x))",
            [8, 0, -2, 9],
        ),
        (
            (
                "total number of elements across sublists",
                "number of all inner entries",
                "combined length of the sublists",
            ),
            "sum(map(len,x))",
            [4, 0, 2, 3],
        ),
        (
            (
                "nonempty sublists in original order",
                "list without empty rows",
                "nested list with empty sublists removed",
            ),
            "[row for row in x if row]",
            [[[1, 2], [3, 2]], [], [[-1], [-1]], [[0, 3], [6]]],
        ),
    ]:
        yield (
            words[0],
            "a list of lists of integers",
            words,
            expr,
            list(zip(examples, ys, strict=True)),
        )


GROUPS = (
    (("sum", "total", "combined sum"), "sum(a)", sum),
    (("average", "mean", "arithmetic mean"), "sum(a) / len(a)", statistics.mean),
    (("minimum", "lowest value", "smallest number"), "min(a)", min),
    (("maximum", "highest value", "largest number"), "max(a)", max),
    (
        ("distinct count", "count of unique numbers", "number of different values"),
        "len(set(a))",
        lambda a: len(dict.fromkeys(a)),
    ),
    (
        (
            "count of negatives",
            "number of negative entries",
            "count of values below zero",
        ),
        "sum(x < 0 for x in a)",
        lambda a: len([v for v in a if v < 0]),
    ),
    (
        (
            "ascending list",
            "sorted list retaining repeats",
            "values in ascending order as a list",
        ),
        "sorted(a)",
        sorted,
    ),
    (
        (
            "total of positive values",
            "sum of values over zero",
            "sum of positive entries",
        ),
        "sum(x for x in a if x > 0)",
        lambda a: sum(max(0, v) for v in a),
    ),
)


def catalog():
    """Check local source and fixed inputs before substituting any teacher names."""
    families = defaultdict(list)
    driver = "import json,sys\nprint(json.dumps(local_task(json.load(sys.stdin))))\n"
    for label, kind, words, formula, tests in exercises():
        expr = re.sub(r"\bx\b", "(local_values)", formula)
        head = "def local_task(local_values):\n    "
        body = "return " + expr
        for data, want in tests:
            verify(
                Example("exercise", label, head + body + "\n", want, driver=driver),
                json.dumps(data),
            )
        families[kind].append((words, head, body, "\n"))
    fixtures = [
        [("p", -1), ("q", 3), ("p", 5), ("q", 0), ("p", 5)],
        [("one", 0)],
        [("a", 1.5), ("a", -4.5)],
        [("x", -1), ("y", 2), ("x", -5)],
    ]
    for words, expr, oracle in GROUPS:
        head = "import json\nimport sys\n\nrows = json.load(sys.stdin)\n"
        body = (
            "groups = {}\nfor r in rows:\n    groups.setdefault(r['category_key'], []).append(r['measure_key'])\n"
            "result = {k: " + expr + " for k, a in groups.items()}"
        )
        tail = "\nprint(json.dumps(result))\n"
        for data in fixtures:
            rows = [dict(category_key=k, measure_key=v) for k, v in data]
            expected = {k: oracle([x for key, x in data if key == k]) for k, _ in data}
            verify(
                Example("group", words[0], head + body + tail, expected),
                json.dumps(rows),
            )
        families["report"].append((words, head, body, tail))
    return families


def describe(kind, first, second, metric, style, quote):
    if kind == "report":
        k, v = f"`{first}`", f"`{second}`"
        return (
            f"Read JSON rows from stdin. Group by {k}. Print a JSON dictionary of the {metric} of {v} for each group.",
            f"For every {k}, compute the {metric} of {v}. Read a JSON list on stdin and print an object keyed by category.",
            f"Write Python to map each {k} to the {metric} of {v}. Input is a JSON array of records on stdin, output a JSON object.",
            f"Using {k} as the key, return the {metric} of {v} per key. Read records from stdin as a JSON array and print the dictionary as JSON.",
            f"From a JSON array on standard input produce a JSON object with one key per {k} and the {metric} of {v} as its value.",
            f"Read a JSON list from stdin, group on {k} and calculate the {metric} of {v}. Write the mapping to stdout as JSON.",
            f"Accept an array of JSON objects on stdin and print a JSON mapping from each {k} to its {metric} of {v}.",
        )[style]
    sig = f"{first}({second})"
    if quote:
        sig = f"`{sig}`"
    return (
        f"Implement {sig}. It takes {kind} and returns the {metric}.",
        f"Write Python function {sig} for {kind}. Return the {metric}.",
        f"Given {kind}, return the {metric}. Define {sig} in Python.",
        f"In Python, create {sig}. Input: {kind}. Output: the {metric}.",
        f"I need the {metric} from {kind}. Write the Python function {sig}.",
        f"Provide {sig}, taking {kind} and returning the {metric}.",
        f"Code a function {sig} that returns the {metric} when given {kind}.",
    )[style]


def sample(kind, task, first, second, style, variant, quote, mode):
    words, head, body, tail = task
    prompt = describe(kind, first, second, words[variant], style, quote)
    if kind == "report":
        body = body.replace("'category_key'", repr(first)).replace(
            "'measure_key'", repr(second)
        )
    else:
        head = f"def {first}({second}):\n    "
        body = body.replace("local_values", second)
    prefix = "# " + prompt + "\n" + head
    request, answer = requests(
        (prompt, head + body + tail, prefix, body + tail, prefix, body, tail)
    )[mode]
    return prompt, request, answer


def build(data, vocabulary, exclude, output, tok, rounds=128, validation_rounds=4):
    if min(rounds, validation_rounds) < 1:
        raise ValueError("Expected positive rounds")
    source = data / "source.json"
    baseline = json.loads(source.read_text())
    tok.check_fingerprint(baseline["tokenizer"], str(data))
    if baseline["grounding"] != 1:
        raise ValueError("Expected literal cleaning contrasts")
    splits = {}
    excluded = set(json.loads(exclude.read_text()))
    used = set(excluded)
    for split in ("train", "validation"):
        path = data / (split + ".jsonl")
        if sha256(path) != baseline["splits"][split]["sha256"]:
            raise ValueError("Changed replay data")
        splits[split] = list(map(json.loads, path.read_text().splitlines()))
        for row in splits[split]:
            identifiers = {row["name"], row["fixed"]} - {None}
            if identifiers & excluded:
                raise ValueError("Reserved name in replay data")
            used.update(identifiers)
    bank = catalog()
    total = rounds + validation_rounds
    seed = SEED + 149
    rng = random.Random(seed)
    pools, teacher, sources = collect(vocabulary, set())
    funcs = teacher_names(pools["functions"], used, (len(bank) - 1) * 4 * total, rng)
    fields = teacher_names(
        pools["fields"], used, ((len(bank) - 1) * 5 + 9) * total, rng
    )
    meta = dict(
        seed=seed,
        grounding=1,
        teacher=teacher,
        sources=sources,
        tokenizer=tok.fingerprint,
        exclude=sha256(exclude),
        replay=sha256(source),
        skills={k: len(v) for k, v in bank.items()},
        splits={},
    )
    output.mkdir(parents=True, exist_ok=False)
    for split, rows in splits.items():
        valid = split == "validation"
        count = validation_rounds if valid else rounds
        path = output / (split + ".jsonl")
        initial = len(rows)
        for family, (kind, tasks) in enumerate(bank.items(), start=1):
            pairs = [
                pair
                for pair in itertools.combinations(range(len(tasks)), 2)
                if (pair[1] - pair[0] == 2) == valid
            ]
            rng.shuffle(pairs)
            for idx in range(count * 3):
                mode = idx % 3
                report = kind == "report"
                swap = (idx // 3) % 2 == 1 if report else mode != 0
                fixed = (funcs if swap and not report else fields).pop()
                pool = fields if swap or report else funcs
                keys = (pool.pop(), pool.pop())
                style = 6 if valid else rng.randrange(6)
                quote = rng.random() < 0.5
                variant = rng.randrange(3)
                for name, choice in itertools.product(keys, pairs[idx % len(pairs)]):
                    a, b = (fixed, name) if swap else (name, fixed)
                    question, request, answer = sample(
                        kind, tasks[choice], a, b, style, variant, quote, mode
                    )
                    row = dict(
                        grid=f"general-{split}-{family}-{idx}",
                        skill="report" if report else "function",
                        name=name,
                        fixed=fixed,
                        operation=1000 * family + choice,
                        axis=kind,
                        phrase=question,
                        request=request,
                        answer=answer,
                    )
                    if quote and not report and mode == 0:
                        row["answer_cuts"] = [4]
                    rows.append(row)
        with path.open("x") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)
        meta["splits"][split] = dict(
            examples=len(rows), replay=initial, sha256=sha256(path)
        )
    if funcs or fields:
        raise ValueError("Unused identifiers")
    write_json(output / "source.json", meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "vocabulary", "exclude", "output", "tokenizer"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    res = build(
        args.data,
        args.vocabulary,
        args.exclude,
        args.output,
        HFTokenizer(args.tokenizer),
    )
    print(res["skills"], res["splits"])
