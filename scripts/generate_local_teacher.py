"""Local-only vocabulary and request distillation. Never request or execute code."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL = "gpt-oss:20b"
DIGEST = "f38aa0c53da5f8c49d08c43a99df24ff53167fe68e24664a7777288e7656fdfe"
GIB = 1 << 30
ENDPOINT = "http://127.0.0.1:11434/api/"
SECTORS = [
    "maritime freight operations",
    "specialty insurance claims",
    "inventory replenishment",
    "catering and banquet operations",
    "retail banking settlement",
    "hotel reservations",
    "building maintenance",
    "ecommerce fulfillment",
    "film distribution accounting",
    "furniture manufacturing",
    "public transit ridership",
    "coffee roasting and distribution",
    "soccer ticket sales",
    "electric utility billing",
    "printing and publishing",
    "music venue scheduling",
    "grocery wholesale",
    "wine production",
    "software subscriptions",
    "payroll reconciliation",
    "property management",
    "cargo aviation",
    "auto repairs",
    "rail infrastructure",
    "ceramic tile production",
    "textile sourcing",
    "recycling operations",
    "food delivery",
    "appliance leasing",
    "outdoor advertising",
    "digital marketing analytics",
    "university budgeting",
    "orchard harvest economics",
    "customer support queues",
    "mortgage servicing",
    "farm machinery rentals",
    "construction project estimates",
    "dairy distribution",
    "convention centers",
    "retail apparel",
    "campground management",
    "ski resort operations",
    "telecommunications",
    "retirement plan accounting",
    "film production budgets",
    "road tolls",
    "bookstore management",
    "fashion returns",
    "solar installation",
    "city procurement",
    "electronics assembly",
    "nonprofit donations",
    "courier dispatching",
    "software testing metrics",
    "brick manufacturing",
    "restaurant franchises",
    "cloud storage costs",
    "car auctions",
    "cycling tours",
    "swimming pool admissions",
    "parcel consolidation",
    "lumber mills",
    "museum operations",
    "metals trading",
]


class LocalOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError("No redirects from loopback")


client = urllib.request.build_opener(urllib.request.ProxyHandler({}), LocalOnly())


def request(name, payload=None):
    raw = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        ENDPOINT + name, raw, {"Content-Type": "application/json"}
    )
    with client.open(req, timeout=180 if raw else 4) as reply:
        if reply.geturl() != ENDPOINT + name:
            raise RuntimeError("Unexpected teacher address")
        return json.loads(reply.read(1_000_000))


def memory():
    stats = subprocess.check_output(["vm_stat"], text=True)
    page = int(stats.split("page size of ")[1].split()[0])
    v = {
        k: int(n.strip().strip(".")) * page
        for k, sep, n in (s.partition(":") for s in stats.splitlines())
        if sep and n.strip().strip(".").isdigit()
    }
    return v["Pages free"] + v["File-backed pages"], v["Swapouts"]


def check(output, baseline, initial=False):
    for path in (output, output.parent, PROJECT_ROOT / "python_model_2b_literal"):
        if (path / "STOP").exists() or (path / "CANCELLED").exists():
            raise InterruptedError("Stop requested")
    head, swap = memory()
    if (
        swap - baseline > 128 * 1024**2
        or shutil.disk_usage(output.parent).free < 29 * GIB
    ):
        raise RuntimeError("Swap or disk limit")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 8137))
    files = subprocess.run(
        ["lsof", "-nP", "-F", "n", "-u", str(os.getuid())],
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
    ).stdout.splitlines()
    if not files or any(
        s.startswith("n" + str(PROJECT_ROOT) + "/")
        and (".pth" in s or s.endswith(".f32"))
        for s in files
    ):
        raise RuntimeError("Stop local inference or training before generating")
    active = request("ps")["models"]
    if active and (
        initial
        or len(active) != 1
        or active[0]["name"] != MODEL
        or active[0]["digest"] != DIGEST
    ):
        raise RuntimeError("Unexpected resident model")
    if not active and head < 16 * GIB or active and head < 1.5 * GIB:
        raise MemoryError("Insufficient room for teacher")
    return head / GIB, (swap - baseline) / 1024**2


def vocabulary(i):
    props = {}
    for key, count in [
        ("fields", 32),
        ("functions", 10),
        ("questions", 4),
        ("requests", 3),
    ]:
        props[key] = dict(
            type="array", items=dict(type="string"), minItems=count, maxItems=count
        )
    schema = dict(
        type="object",
        properties=props,
        required=list(props),
        additionalProperties=False,
    )
    prompt = (
        f"Create diverse training material for a junior Python data analyst in {SECTORS[i]}. "
        "Respond with JSON only. Use invented examples. No code, real names, private or external data. "
        "fields: 32 different plausible numeric column names specific to this industry. "
        "Use two lowercase English words separated by one underscore. Pick interesting vocabulary, vary both words. "
        "functions: ten distinct neutral function names like summarize_tolls or review_fares, two lowercase words joined by one underscore. "
        "Do NOT specify a statistic in a name. questions: four short business requests each containing literally FIELD and METRIC exactly once, "
        'like "For our ticket ledger, calculate the METRIC of FIELD." Each must work unchanged with any numeric field and any statistic. '
        "requests: three short instructions each containing literally SIGNATURE and METRIC exactly once, "
        'like "Implement SIGNATURE to return the METRIC." Vary the wording. No conditions, no other operations, no formatting. '
        "Keep questions and requests under 16 words each. Avoid quotation marks inside the strings."
    )
    return dict(
        model=MODEL,
        prompt=prompt,
        format=schema,
        think="low",
        stream=False,
        keep_alive="75s",
        options=dict(temperature=0.85, seed=4017 + i, num_ctx=3072, num_predict=1152),
    )


TASKS = [
    "sum all entries, use the word sum or total",
    "arithmetic mean, use the word mean or average",
    "median, use the word median",
    "minimum, use the word minimum or lowest or smallest",
    "maximum, use the word maximum or highest or largest",
    "count distinct values, use the word distinct or unique or different and count or number or many",
    "count missing values, use the word missing or null and count or number or many",
    "count strictly negative values, use the word negative and count or number or many",
    "range: maximum minus minimum",
    "sum strictly positive values",
    "count strictly positive values",
    "values sorted ascending keeping duplicates",
    "deduplicate values preserving order of first occurrence",
    "sum of squares",
    "sum of absolute values",
    "count zero entries",
    "number of all list entries",
    "values sorted descending keeping duplicates",
    "last value minus first value",
    "sum of FIRST minus sum of SECOND",
    "sum of row-wise products of FIRST and SECOND",
    "sum FIRST where SECOND is strictly positive",
    "count rows where FIRST is greater than SECOND",
]


def operations(i):
    op = i % len(TASKS)
    style = (
        "Use terse professional phrasing.",
        "Use natural conversational analytics questions.",
    )[i // len(TASKS)]
    markers = (
        "the literal words FIRST and SECOND, each once in that order"
        if op >= 19
        else "the literal word FIELD exactly once"
    )
    prompt = (
        f"Generate 18 distinct, short English data analyst requests to calculate: {TASKS[op]}. {style} "
        f"Include {markers} as column placeholders in every request, no backticks. "
        "Do not change the mathematical operation. No time windows, extra filters, thresholds, grouping, ranking, examples, explanations, source code, hints, or business context. "
        "Use the whole input. One sentence of 4 to 14 words per request. Vary sentence structure, placement of placeholders and vocabulary. JSON only."
    )
    schema = dict(
        type="object",
        properties=dict(
            queries=dict(
                type="array", minItems=18, maxItems=18, items=dict(type="string")
            )
        ),
        required=["queries"],
        additionalProperties=False,
    )
    return dict(
        model=MODEL,
        prompt=prompt,
        format=schema,
        think="low",
        stream=False,
        keep_alive="75s",
        options=dict(temperature=0.9, seed=51791 + i, num_ctx=3072, num_predict=1280),
    )


# The head learns which clause changes the program. Keep the null policy
# separate so the exact same operation can be requested with or without it.
CLEAN_OPS = (0, 1, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22)
CLEAN_TOPICS = [TASKS[i] for i in CLEAN_OPS] + [
    "skip null items only while retaining all numbers, even zeros",
    "ignore missing numeric values represented as null",
    "discard nulls but not zeros before performing the calculation",
    "skip rows with null in the requested column; at least one number remains",
    "remove only null values from the input series",
]


def cleaning(i):
    topic = CLEAN_TOPICS[i]
    if i >= len(CLEAN_OPS):
        instruction = (
            f"Write 12 short, standalone imperative sentences meaning: {topic}. "
            "Mention null or nulls explicitly. Do not name a column, variable, operation, or specific metric. "
            "Vary the verb and where the word null appears."
        )
    else:
        fields = (
            "the exact placeholder FIRST and then SECOND once each"
            if CLEAN_OPS[i] >= 19
            else "the exact placeholder FIELD once"
        )
        instruction = (
            f"Write 12 different short, precise English analyst instructions for this calculation: {topic}. "
            f"Use {fields}. Use plain unquoted placeholders. Vary between questions and imperative requests. "
            "Ask for the whole result. No nulls, missing data, other filters, extra metrics, or assumptions."
        )
    job = operations(0)
    job["format"]["properties"]["queries"].update(minItems=12, maxItems=12)
    job["prompt"] = instruction + (
        " Use 4 to 15 words per sentence. No symbols except commas and sentence punctuation. "
        "Do not output code, examples, explanations, or solutions. JSON only."
    )
    job["options"].update(seed=98314 + i, num_predict=1024)
    return job


# List operations in the same order as prepare_breadth.catalog(), followed by
# two-column calculations, grouped reports and whole-column operations.
CONTRAST_OPS = (
    *range(3000, 3009),
    19,
    20,
    21,
    22,
    *range(6000, 6008),
    0,
    1,
    3,
    4,
    5,
    7,
    8,
    9,
)
CONTRAST_TOPICS = (
    "a list of each string's length",
    "a list with each string converted to uppercase",
    "a list with whitespace trimmed from both ends of each string individually",
    "a single integer equal to the total character count across all strings",
    "one string made by joining the items with a comma and no extra space",
    "the list after removing only empty strings",
    "a list with each string converted to lowercase",
    "a list containing the first occurrence of each string in original order",
    "a list sorted in ascending lexicographic order, including duplicates",
    "total of the first column minus total of the second column",
    "one number adding up the products of the two values in each record",
    "total the first column only for rows with a strictly positive second column",
    "count the rows where the first number is strictly larger than the second",
    "sum",
    "arithmetic mean",
    "minimum",
    "maximum",
    "number of distinct values",
    "count of strictly negative numbers",
    "list sorted in ascending order",
    "sum of strictly positive values",
    "sum",
    "arithmetic mean",
    "minimum",
    "maximum",
    "number of distinct values",
    "count of strictly negative values",
    "range computed as maximum minus minimum",
    "sum of strictly positive values",
)


def contrasts(i):
    topic = CONTRAST_TOPICS[i]
    op = CONTRAST_OPS[i]
    if 3000 <= op < 4000:
        purpose = f"An input list of strings is provided. Ask for {topic}. Keep all entries in the original order unless the task itself changes that. Do not name the function or input."
    elif op >= 6000:
        purpose = f"Ask for the {topic} of the numeric measurement separately for each group. No column names, refer to groups and measurements."
    elif op >= 19:
        purpose = f"Two numeric columns are supplied. Ask for this: {topic}. Refer to columns as first and second. Never use names."
    else:
        purpose = f"One column of numbers is supplied. Ask for its {topic}. Use the entire column and no grouping. Do not name the column."
    job = cleaning(0)
    job["format"]["properties"]["queries"].update(minItems=8, maxItems=8)
    job["prompt"] = (
        "Write eight different short English instructions for a programmer. "
        + purpose
        + " Use a variety of natural language. Each should be a standalone imperative sentence of 5 to 18 words. Avoid symbols, code, variable names, examples, explanations, solutions, extra conditions or special cases. JSON only."
    )
    job["options"].update(seed=113718 + i)
    return job


def generate(output, kind, first=0, end=None):
    if sys.platform != "darwin":
        raise RuntimeError("This resource guard requires macOS")
    jobs = {
        "vocabulary": (SECTORS, vocabulary),
        "operations": (TASKS * 2, operations),
        "cleaning": (CLEAN_TOPICS, cleaning),
        "contrasts": (CONTRAST_TOPICS, contrasts),
    }
    if kind not in jobs:
        raise ValueError("Unknown teacher curriculum")
    topics, payload = jobs[kind]
    if end is None:
        end = len(topics)
    if not (0 <= first < end <= len(topics)):
        raise ValueError("Invalid batch range")
    if first and (output.is_symlink() or not output.is_dir()):
        raise ValueError("Need an existing cache for continuation")
    if first:
        for i in range(first):
            req = output / f"{i:03}.request.json"
            if not req.is_file() or json.loads(req.read_text()) != payload(i):
                raise ValueError("Missing or mismatched prior request")
    with Path(__file__).open("rb") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        version = request("version")["version"]
        if not any(
            m["name"] == MODEL and m["digest"] == DIGEST
            for m in request("tags")["models"]
        ):
            raise RuntimeError("Pinned local model is not installed")
        baseline = memory()[1]
        check(output, baseline, initial=True)
        if first == 0:
            output.mkdir()
        t = time.monotonic()
        for i in range(first, end):
            if time.monotonic() - t > 3600:
                raise TimeoutError("One hour generation limit")
            head, swapped = check(output, baseline)
            job = payload(i)
            req = output / f"{i:03}.request.json"
            dest = output / f"{i:03}.json"
            if dest.exists():
                raise FileExistsError(dest)
            with req.open("x") as f:
                json.dump(job, f)
            print(
                datetime.now().isoformat(timespec="seconds"),
                i,
                topics[i],
                round(head, 2),
                "GiB headroom",
                round(swapped, 2),
                "MiB swap delta",
                flush=True,
            )
            response = request("generate", job)
            if response["model"] != MODEL or not response["done"]:
                raise RuntimeError("Unexpected or incomplete teacher response")
            record = {
                k: response.get(k)
                for k in (
                    "model",
                    "created_at",
                    "response",
                    "done_reason",
                    "prompt_eval_count",
                    "eval_count",
                    "total_duration",
                )
            }
            record.update(
                version=version,
                digest=DIGEST,
                index=i,
                topic=topics[i],
                request_sha256=hashlib.sha256(req.read_bytes()).hexdigest(),
            )
            with dest.open("x") as f:
                json.dump(record, f)
            print(
                "saved",
                i,
                record["done_reason"],
                record["eval_count"],
                "tokens",
                round(record["total_duration"] / 1e9, 1),
                "s",
                flush=True,
            )
            if record["done_reason"] != "stop":
                raise RuntimeError("Incomplete response retained, never resubmit")
            json.loads(record["response"])
        print(
            "Generation complete. Wait for automatic expiry before loading the student.",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "kind", choices=("vocabulary", "operations", "cleaning", "contrasts")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first", type=int, default=0, help="First unsent batch index")
    parser.add_argument("--end", type=int, help="Exclusive last index")
    generate(**vars(parser.parse_args()))
