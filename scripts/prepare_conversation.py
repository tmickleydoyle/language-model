"""Short natural-language questions, grounded tool requests, direct answers and code replay."""

import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.download_python_data import sha256
from scripts.prepare_practice import SEED

TOOL = "calculate_statistics"
HEADER = "Tools: " + TOOL + "\n"
METRICS = {
    "median": (
        "median",
        "med",
        "mdeian",
        "medain",
        "50th percentile",
        "p50",
        "middle value when sorted",
    ),
    "mean": ("mean", "average", "avg", "arithmetic mean", "avrg", "averge"),
    "sum": ("sum", "total", "grand total", "total amount"),
    "max": ("maximum", "max", "highest", "peak", "largest", "biggest"),
    "min": ("min", "minimum", "smallest", "lowest"),
    "range": ("range", "spread", "highest minus lowest"),
    "count": ("count", "number of entries", "number of values", "length"),
    "negative": ("count of negatives", "negative count", "number below zero"),
    "distinct": ("unique count", "distinct count", "number of different values"),
}
PAIRS = [
    ("sum", "mean"),
    ("min", "max"),
    ("max", "min"),
    ("mean", "median"),
    ("median", "max"),
    ("median", "mean"),
    ("min", "median"),
    ("sum", "max"),
    ("min", "max", "median", "mean"),
]
MATH = {
    "percent": [
        "what is A% of B",
        "how much is A percent of B",
        "calculate A pct of B",
        "A% of B",
        "A percent on $B",
        "bonus: A% of $B",
    ],
    "subtract": [
        "A - B",
        "A minus B",
        "subtract B from A",
        "A less B",
        "i had A and spent B, how much is left",
        "A-B",
    ],
    "multiply": [
        "A times B",
        "A x B",
        "A * B",
        "A*B",
        "multiply A by B",
        "A units at $B each, sales total",
        "A items for $B apiece, total revenue",
    ],
    "divide": [
        "A / B",
        "A divided by B",
        "split A between B people",
        "A/B",
        "divide A by B",
        "A split B ways",
    ],
    "sum": ["A + B", "A+B", "A plus B", "add A and B", "add A to B"],
    "growth": [
        "from A to B, percentage change",
        "sales moved from A to B. what is the growth rate",
        "was A now B what % increase",
        "revenue went from $A to $B, how much did we grow",
        "growth % from A to B",
        "clicks, A last month and B this month. percent change",
        "percentage increase from A to B",
    ],
    "margin": [
        "sold at $A, cost $B, what is my margin",
        "revenue A and costs B. gross margin",
        "margin % on sales of A and cost of B",
        "selling price A cost B, profit margin",
        "we took in A and paid B, what is the margin",
        "sale price A cost B margin %",
    ],
    "profit": [
        "sales were A and cost was B. what is the profit",
        "gross profit on revenue A and costs B",
        "sold at $A paid $B profit",
        "revenue A costs B net profit",
        "earned A spent B. profit in dollars",
    ],
}
LEAD = [
    "",
    "",
    "",
    "hey ",
    "quick one: ",
    "can you do ",
    "can u tell me ",
    "please work out ",
    "need ",
    "figure out ",
    "pls calculate ",
    "whats ",
    "what is ",
    "what’s ",
    "show me ",
    "get me the ",
    "i need the ",
    "could you find the ",
]
TAIL = ["", "?", "?", " please", " for me", " pls", " thx", " real quick", " asap", "."]
MISSING = "Which numbers should I use?"
SCOPE = "Which values should be included?"
INTENT = "What would you like to calculate?"


def render_call(ops):
    return json.dumps(
        dict(name=TOOL, arguments=dict(operations=ops)), separators=(",", ":")
    )


def numeric_answer(op, values):
    # Use exact rational arithmetic; omit non-terminating decimals from direct targets.
    x = list(map(Fraction, values))
    if op == "median":
        value = statistics.median(x)
    elif op == "mean":
        value = statistics.mean(x)
    elif op == "sum":
        value = sum(x)
    elif op == "min":
        value = min(x)
    elif op == "max":
        value = max(x)
    elif op == "count":
        value = len(x)
    elif op == "range":
        value = max(x) - min(x)
    elif op == "negative":
        value = sum(v < 0 for v in x)
    elif op == "distinct":
        value = len(set(x))
    else:
        a, b = x
        if op == "percent":
            value = a * b / 100
        elif op == "growth":
            value = (b - a) * 100 / a
        elif op == "margin":
            value = (a - b) * 100 / a
        elif op in ("profit", "subtract"):
            value = a - b
        elif op == "multiply":
            value = a * b
        elif op == "divide":
            value = a / b
        else:
            raise ValueError(op)
    if 10000 % value.denominator:
        return None
    return format(float(value), ".4f").rstrip("0").rstrip(".")


def fingerprint(text):
    return " ".join(
        re.sub(r"[-+]?\d+(?:[.]\d+)?", "@", text.casefold()).strip(" !?.").split()
    )


def generate(rng, n, blocked, seen):
    pick = rng.choice
    rows = []

    def ask(q, answer, kind, tool=True):
        prompt = (HEADER if tool else "") + q.strip()
        if fingerprint(q) in blocked or prompt in seen or not answer:
            return False
        seen.add(prompt)
        rows.append(
            dict(kind=kind, request=dict(mode="prompt", prompt=prompt), answer=answer)
        )
        return True

    def fill(count, emit):
        for _ in range(count * 100):
            if emit():
                count -= 1
            if not count:
                return
        raise ValueError("Ran out of distinct prompts")

    def values(small=False):
        limit = 12 if small else 475
        length = pick([3, 3, 3, 4, 5] if small else [2, 3, 3, 4, 5, 6, 8, 10])
        nums = [str(rng.randint(0 if small else -65, limit)) for _ in range(length)]
        if rng.random() < 0.12:
            nums[-1] = nums[0]
        if not small and rng.random() < 0.25:
            nums = [x + pick([".25", ".5", ".0", ".75"]) for x in nums]
        sep = pick([", ", ", ", ", ", ",", " ", " ", "; ", chr(10), chr(9)])
        data = sep.join(nums)
        if rng.random() < 0.2:
            data = "[" + data + "]"
        return nums, data

    def stat(pair=False, direct=False, follow=False):
        ops = (
            pick(PAIRS)
            if pair
            else [pick(list(METRICS) + ["median"] * 3 + ["mean", "sum"])]
        )
        nums, data = values(direct)

        def term(op):
            return op if rng.random() < 0.45 else pick(METRICS[op])

        words = pick([" and ", " & ", " + ", ", "]).join(term(op) for op in ops)
        if follow:
            q = (
                "Previous values: "
                + data
                + chr(10)
                + pick(
                    [
                        "and the ",
                        "same list, ",
                        "now get the ",
                        "how about ",
                        "what about their ",
                        "can we get the ",
                        "do the ",
                        "ok now the ",
                    ]
                )
                + words
                + pick([" too?", " instead", "?", " please"])
            )
        else:
            unit = pick(
                [
                    "",
                    "",
                    " these",
                    " my numbers",
                    " the amounts",
                    " the scores",
                    " these delays",
                    " this list",
                    " these sales",
                ]
            )
            q = pick(
                [
                    pick(LEAD)
                    + words
                    + pick([" of ", " for ", " in ", " on ", " "])
                    + data,
                    pick(LEAD)
                    + words
                    + pick([" of", " for", " in"])
                    + unit
                    + ": "
                    + data,
                    words + pick([": ", " = ", chr(10)]) + data,
                    data + pick([" - ", " ", chr(10), ". "]) + pick(LEAD) + words,
                    "here are"
                    + (unit or " the values")
                    + ": "
                    + data
                    + ". what is the "
                    + words,
                ]
            ) + pick(TAIL)
            if not pair and not direct and rng.random() < 0.3:
                text = {
                    "sum": "add these up",
                    "mean": "average these",
                    "count": "how many values",
                    "negative": "how many are negative",
                    "distinct": "how many unique numbers",
                    "median": "give me the median",
                    "min": "which is the lowest",
                    "max": "which is highest",
                    "range": "give me the range",
                }[ops[0]]
                q = pick(LEAD) + text + " " + data + pick(TAIL)
        return ask(
            q,
            numeric_answer(ops[0], nums) if direct else render_call(ops),
            "direct"
            if direct
            else "followup"
            if follow
            else "pair"
            if pair
            else "stats",
            not direct,
        )

    def math_task(direct=False):
        op = pick(list(MATH))
        a, b = (
            rng.randint(2, 15 if direct else 98),
            rng.randint(1, 12 if direct else 85),
        )
        if op == "divide":
            a *= b
        if op in ("margin", "growth"):
            a = pick([10, 20, 40, 50, 100, 200, 250, 500, 1000])
            b = pick([1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 15, 18]) * a // 10
        if op == "percent":
            a = pick([5, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75])
            b *= 10
        suffix = (
            "k"
            if not direct
            and op in ("growth", "profit", "margin")
            and rng.random() < 0.2
            else ""
        )
        text = (
            pick(MATH[op]).replace("A", str(a) + suffix).replace("B", str(b) + suffix)
        )
        return ask(
            pick(LEAD) + text + pick(TAIL),
            numeric_answer(op, [a, b]) if direct else render_call([op]),
            "direct" if direct else "arithmetic",
            not direct,
        )

    def refuse():
        x, data = values()
        op = pick(list(METRICS))
        lead = pick(LEAD)
        end = pick(TAIL)
        question, label = pick(
            [
                (
                    lead
                    + op
                    + pick(
                        [
                            " for last month",
                            " please",
                            " of these",
                            " for that account",
                            " for our business",
                            " of revenue",
                            " using my file",
                            " for the year",
                            " for those",
                            " on the spreadsheet",
                            " of the order",
                            "",
                        ]
                    ),
                    MISSING,
                ),
                (
                    lead
                    + op
                    + " of "
                    + data
                    + pick(
                        [
                            " if paid",
                            " by store",
                            " in 2024",
                            " excluding returns",
                            " where customer is active",
                            " without the top two",
                            " above 10",
                            " by team",
                            " after tax",
                            " minus overhead",
                            " ignoring outliers",
                            " and save it",
                            " by week",
                            " over the last quarter",
                        ]
                    ),
                    SCOPE,
                ),
                (
                    lead
                    + pick(
                        [
                            "weighted average",
                            "standard deviation",
                            "variance",
                            "mode",
                            "rolling mean",
                            "moving average",
                            "second largest",
                            "top 5",
                            "geometric mean",
                            "annualized growth",
                            "project expenses",
                        ]
                    )
                    + " for "
                    + data,
                    SCOPE,
                ),
                (
                    lead
                    + pick(
                        [
                            "check",
                            "look at",
                            "do",
                            "plot",
                            "change",
                            "export",
                            "compare",
                            "process",
                            "fix",
                            "review",
                            "explain",
                        ]
                    )
                    + " "
                    + data,
                    INTENT,
                ),
                (
                    lead
                    + pick(
                        [
                            "divide " + x[0] + " by 0",
                            "growth from 0 to " + x[1],
                            op + " of []",
                            op + " of " + x[1] + ", unknown, " + x[0],
                            "can you do that again",
                        ]
                    ),
                    MISSING,
                ),
            ]
        )
        return ask(question + end, label, "clarify", rng.random() < 0.85)

    def code():
        op = pick(["sum", "mean", "median", "max", "min", "count"])
        form = {
            "mean": "sum(a) / len(a)",
            "median": "statistics.median(a)",
            "count": "len(a)",
        }.get(op, op + "(a)")
        src = (
            "import json\n"
            + ("import statistics\n" if op == "median" else "")
            + "import sys\n\na = json.load(sys.stdin)\nresult = "
            + form
            + "\nprint(json.dumps(result))\n"
        )
        q = (
            pick(
                [
                    "python: ",
                    "write a Python script to get the ",
                    "can you write python code for the ",
                    "need code in python to compute the ",
                    "make me a small python script for the ",
                    "give me python for the ",
                ]
            )
            + pick(METRICS[op][:2])
            + pick(
                [
                    " of a list of numbers",
                    " of numeric values",
                    " of some numbers",
                    " of a nonempty numeric array",
                    " of user supplied numbers",
                ]
            )
            + pick(
                [
                    ". Read JSON from stdin and print one number.",
                    ". Input is a JSON list on stdin. Output only the answer.",
                    " using sys.stdin and json",
                    " from a JSON array on standard input",
                    " (JSON array on stdin, print result)",
                ]
            )
        )
        return ask(q, src, "code", False)

    for count, gen in [
        (150, stat),
        (46, lambda: stat(pair=True)),
        (95, math_task),
        (36, lambda: stat(follow=True)),
        (65, refuse),
        (55, lambda: stat(direct=True)),
        (26, lambda: math_task(direct=True)),
        (22, code),
    ]:
        fill(count * n, gen)
    return rows


def build(output, held, tools, teacher):
    rng = random.Random(SEED)
    hold = json.loads(held.read_text())
    blocked = {fingerprint(t["question"]) for t in hold}
    seen = set()
    for t in hold:
        seen.update([t["question"], HEADER + t["question"]])
    # Keep the four user-facing regressions separate from training too.
    for q in (
        "what is the median of 1, 2, 3",
        "What is the median of 9, 2, 7?",
        "What is the median of 14, -5, 2, 6?",
        "What is the median of 1, 8, 8, 12, -3?",
    ):
        seen.update([q, HEADER + q])
    sources = [
        json.loads((folder / "source.json").read_text()) for folder in [tools, teacher]
    ]
    if sources[0]["tokenizer"] != sources[1]["tokenizer"]:
        raise ValueError("Mismatched tokenizers")
    report = dict(
        seed=SEED,
        tokenizer=sources[0]["tokenizer"],
        held=sha256(held),
        replay=[sha256(p / "source.json") for p in (tools, teacher)],
        splits={},
    )
    output.mkdir(parents=True, exist_ok=False)
    for split, n in [("validation", 1), ("train", 10)]:
        rows = generate(rng, n, blocked, seen)
        for folder, manifest, count, category in zip(
            (tools, teacher), sources, (28, 22), ("dataset", "python"), strict=True
        ):
            path = folder / (split + ".jsonl")
            if sha256(path) != manifest["splits"][split]["sha256"]:
                raise ValueError("Changed replay")
            pool = [
                r
                for r in map(json.loads, path.read_text().splitlines())
                if r.get("kind") != "python"
            ]
            rng.shuffle(pool)
            left = count * n
            for r in pool:
                key = (
                    json.dumps(r["request"], sort_keys=True)
                    if r["request"]["mode"] != "prompt"
                    else r["request"]["prompt"]
                )
                if key in seen or fingerprint(key) in blocked:
                    continue
                seen.add(key)
                rows.append(dict(r, kind=category))
                left -= 1
                if not left:
                    break
            if left:
                raise ValueError("Insufficient replay")
        rng.shuffle(rows)
        path = output / (split + ".jsonl")
        with path.open("x") as f:
            for item in rows:
                print(json.dumps(item), file=f)
        report["splits"][split] = dict(
            sha256=sha256(path), counts=dict(Counter(r["kind"] for r in rows))
        )
    with (output / "source.json").open("x") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("output", "held", "tools", "teacher"):
        parser.add_argument("--" + key, required=True, type=Path)
    print(build(**vars(parser.parse_args())))
