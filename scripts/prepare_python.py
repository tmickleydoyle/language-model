#!/usr/bin/env python3
"""Prepare single-file Python training examples without executing downloaded code."""

import argparse
import ast
import hashlib
import json
import random
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.data.code_samples import infill_sample
from language_model.data.token_dataset import (
    TokenFileWriter,
    write_meta,
    write_window_starts,
)
from language_model.tokenizer_hf import HFTokenizer

SOURCE = "nvidia/OpenCodeInstruct"
REVISION = "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d"
CONTEXT = 1024
FENCE = re.compile(r"^`{3}(?:python|py)\s*\n(.*?)\n`{3}$", re.S | re.I)
DISALLOWED = {
    "subprocess",
    "socket",
    "ctypes",
    "pickle",
    "marshal",
    "smtplib",
    "ftplib",
    "telnetlib",
    "http",
    "urllib",
    "webbrowser",
    "multiprocessing",
    "pdb",
    "runpy",
    "importlib",
    "pty",
    "ssl",
    "shutil",
    "builtins",
    "resource",
}


def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def accepted(row):
    if float(row["average_test_score"] or 0) != 1.0:
        return None
    try:
        checks = json.loads(row["tests_execution_status"])
        judge = json.loads(row["llm_judgement"])
        if not isinstance(checks, list) or len(checks) < 5 or set(checks) != {"pass"}:
            return None
        if (
            min(
                judge[k]["score"]
                for k in ("logical_correctness", "requirement_conformance")
            )
            < 4
        ):
            return None
    except (KeyError, TypeError, ValueError):
        return None
    prompt = row["input"].strip()
    # A solution that reproduces the sample output isn't an answer to a
    # request to classify the supplied implementation and explain why.
    if re.search(r"\bclassify (?:this|the given) function as\b", prompt, re.I):
        return None
    block = FENCE.fullmatch(row["output"].strip())
    if not 15 <= len(prompt) <= 2200 or not block:
        return None
    code = block[1].strip() + "\n"
    if not 50 <= len(code) <= 3200 or "<|" in prompt + code or "```" in code:
        return None
    if re.search(
        r"(?i)\b(?:TODO|FIXME|NotImplementedError|exec|eval|__import__|breakpoint|system|popen|rmtree|unlink)\b",
        code,
    ):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
            compile(tree, "<example>", "exec")
    except (SyntaxError, ValueError, RecursionError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                return None
            names = [node.module or ""]
        else:
            continue
        if any(
            n.split(".")[0] not in sys.stdlib_module_names - DISALLOWED for n in names
        ):
            return None
    return prompt, code, tree


def command_line(tree):
    """Optional stdio entry point for pure positional functions with JSON inputs."""
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(functions) != 1 or not all(
        isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom)) for n in tree.body
    ):
        return None
    fn = functions[0]
    args = fn.args
    if (
        fn.decorator_list
        or fn.name.startswith("_")
        or fn.name in ("json", "sys")
        or not args.args
        or args.kwonlyargs
        or args.kwarg
        or args.vararg
    ):
        return None
    # A JSON value cannot supply a callback. Keep such examples as ordinary
    # functions instead of inventing an uncallable command-line contract.
    parameters = {a.arg for a in args.posonlyargs + args.args}
    if any(
        isinstance(n, (ast.Yield, ast.YieldFrom))
        or (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and (n.func.id in parameters or n.func.id in ("input", "print", "open"))
        )
        for n in ast.walk(fn)
    ):
        return None
    if not any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn)):
        return None
    return (
        '\n\nif __name__ == "__main__":\n    import json\n    import sys\n\n'
        "    arguments = json.load(sys.stdin)\n"
        f"    print(json.dumps({fn.name}(*arguments)))\n"
    )


def collect(paths, root):
    import pyarrow.parquet as pq

    root.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    seen_code = set()
    seen_prompts = set()
    with (
        (root / "train.jsonl").open("x") as train,
        (root / "validation.jsonl").open("x") as val,
    ):
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=512,
                columns=[
                    "input",
                    "output",
                    "id",
                    "average_test_score",
                    "tests_execution_status",
                    "llm_judgement",
                ],
            ):
                for row in batch.to_pylist():
                    result = accepted(row)
                    if not result:
                        continue
                    prompt, code, tree = result
                    key = fingerprint(ast.dump(tree))
                    instruction = fingerprint(" ".join(prompt.lower().split()))
                    if key in seen_code or instruction in seen_prompts:
                        continue
                    seen_code.add(key)
                    seen_prompts.add(instruction)
                    split = "val" if int(key[:8], 16) % 20 == 0 else "train"
                    entry = command_line(tree)
                    if entry and int(key[-2:], 16) % 2 == 0:
                        prompt += "\nWrite a single Python script. Read a JSON array of positional arguments from stdin and print the result as JSON."
                        code += entry
                        compile(code, "<script>", "exec")
                        counts[split + "_wrapped"] += 1
                    text = prompt + "\n" + code
                    record = dict(id=row["id"], prompt=prompt, code=code, text=text)
                    print(
                        json.dumps(record, ensure_ascii=False),
                        file=train if split == "train" else val,
                    )
                    counts[split] += 1
    print(counts)
    info = dict(
        source=SOURCE,
        revision=REVISION,
        license="CC-BY-4.0",
        shards=[p.name for p in paths],
        counts=counts,
    )
    (root / "source.json").write_text(json.dumps(info, indent=2) + "\n")


def instruction_ids(tokenizer, request):
    start, end = (
        tokenizer.special_id("<|im_start|>"),
        tokenizer.special_id("<|im_end|>"),
    )
    encode = tokenizer.encode_literal
    return [
        start,
        *encode("user\n" + request.strip()),
        end,
        *encode("\n"),
        start,
        *encode("assistant\n"),
    ]


def encode_example(tokenizer, record, mode, rng):
    code = record["code"]
    end = [tokenizer.EOS_TOKEN_ID]
    if mode == "infill":
        sample = infill_sample(
            tokenizer, code, rng, CONTEXT, first=record.get("first", 0)
        )
        if sample:
            return "infill", sample
    body = tokenizer.encode_literal(code)
    if mode == "prompt":
        ids = (
            instruction_ids(tokenizer, record["prompt"])
            + body
            + [tokenizer.special_id("<|im_end|>")]
            + end
        )
        if len(ids) <= CONTEXT:
            return mode, ids
    return "prefix", body + end


def encode(root, tokenizer, *, completion=None):
    """Pack causal examples, optionally masking everything before the answer."""
    output = root / "tokens"
    output.mkdir(exist_ok=False)
    counts = {}
    starts = {}
    for split, filename in [("train", "train.jsonl"), ("val", "validation.jsonl")]:
        rng = random.Random(173)
        rows = (root / filename).read_text(encoding="utf-8").splitlines()
        rng.shuffle(rows)
        offsets = []
        mask = bytearray()
        kinds = Counter()
        with TokenFileWriter(output / f"{split}.bin", tokenizer.vocab_size) as writer:
            for line in rows:
                record = json.loads(line)
                if completion is None:
                    mode = rng.choice(
                        ("prompt",) * 4 + ("prefix",) * 3 + ("infill",) * 3
                    )
                    kind, ids = encode_example(tokenizer, record, mode, rng)
                else:
                    kind = record["mode"]
                    context, answer = completion(tokenizer, record, rng)
                    ids = context + answer
                    if not context or not answer or len(ids) > CONTEXT:
                        raise ValueError(f"Invalid {kind} completion: {record['id']}")
                    mask.extend(bytes(len(context)))
                    mask.extend(b"\x01" * len(answer))
                offsets.extend(range(writer.count, writer.count + len(ids), CONTEXT))
                writer.write(ids)
                kinds[kind] += 1
            counts[split] = writer.count
        starts[split] = len(offsets)
        write_window_starts(output, split, offsets)
        if completion is not None:
            (output / f"{split}.mask").write_bytes(mask)
        print(split, kinds, counts[split], "tokens")
    write_meta(
        output,
        tokenizer.vocab_size,
        counts,
        tokenizer.fingerprint,
        starts,
        target_mask=completion is not None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        help="Encode the prepared examples after fitting the tokenizer",
    )
    parser.add_argument("--shards", type=int, default=2)
    args = parser.parse_args()
    if args.tokenizer:
        encode(args.data_dir, HFTokenizer(str(args.tokenizer)))
    else:
        from huggingface_hub import hf_hub_download

        if not 1 <= args.shards <= 50:
            parser.error("Expected 1 to 50 shards")
        paths = [
            Path(
                hf_hub_download(
                    SOURCE,
                    f"data/train-{n:05d}-of-00050.parquet",
                    repo_type="dataset",
                    revision=REVISION,
                    local_dir=args.data_dir / "source",
                )
            )
            for n in range(args.shards)
        ]
        collect(paths, args.data_dir)


if __name__ == "__main__":
    main()
