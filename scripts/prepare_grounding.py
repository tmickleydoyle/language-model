#!/usr/bin/env python3
"""Verified two-name by two-operation grids for literal Python completions."""

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.tokenizer_hf import HFTokenizer
from scripts.analytics_tasks import Example
from scripts.distill_analyst import write_json
from scripts.download_python_data import sha256
from scripts.prepare_analyst import verify
from scripts.prepare_practice import INPUTS, SEED, metrics, requests

DOMAINS = (
    "account agent annual audit bank batch bill branch buyer cash client contract "
    "daily deal delivery depot district entry event factory fee freight fund gross "
    "hourly item job local market monthly net office order package partner payment "
    "plan plant power product project quarter refund region rental report retail "
    "route sales service shift site stock store supplier team ticket trade vendor"
).split()
MEASURES = (
    "amount balance bookings budget bytes calls capacity cases cents charge clicks "
    "cost count credit days delay demand distance dollars errors fees hours income "
    "items jobs load losses margin miles minutes orders output points price profit "
    "quantity rate readings returns revenue sales samples score seconds seats spend "
    "tax time total units value visits volume wait weight yield"
).split()
# One-for-one replacements for the vocabulary above. Matched for BPE length
# in the scratch tokenizer, including the space before a function name.
HELD_DOMAINS = (
    "air airline bar campus base block auto board airport asset box bell build bus "
    "cargo circuit boat card check city class fabric carton coil cloud club code "
    "color company cycle door drive east engine farm cold file garage first floor "
    "form console insurance gate group hire digital home house image import input "
    "key lab grant land fleet hall hardware"
).split()
HELD_MEASURES = (
    "access accuracy assets age angle area averages blocks attendance bonus "
    "benefit boxes change codes copies excess breaks costs allowance customers "
    "charges dates deposits depth expense difference coverage discount duration "
    "energy events factor files final flags flow fuel gap grade height increase "
    "index interest intervals labels debt length lengths level limit links shifts "
    "list delays map marks"
).split()
OPERATIONS = (
    "total",
    "maximum",
    "minimum",
    "mean",
    "distinct count",
    "range",
    "count of negative values",
    "count of positive values",
    "total of positive values",
    "values in ascending order",
)
MODES = ("prompt", "prefix", "infill")
SKILLS = ("basic", "workflow", "function")


def example(skill, name, fixed, change_function, operation, style):
    words, recipe, reference = operation
    phrase = words[style]
    if skill == "function":
        fn, arg = (name, fixed) if change_function else (fixed, name)
        signature = f"{fn}({arg})"
        prompt = (
            f"Write the Python function {signature}. Return the {phrase} for a nonempty list of numbers.",
            f"Given a nonempty numeric list, implement {signature} to return the {phrase}.",
            f"I need the {phrase} of a nonempty list of numbers. Provide Python function {signature}.",
        )[style]
        head = f"def {signature}:\n    "
        body = "return " + recipe.format(v=arg)
        tail = "\n"
        driver = f"import json, sys\nprint(json.dumps({fn}(json.load(sys.stdin))))\n"
    else:
        prompt = (
            f"Read a nonempty JSON array of records from stdin. Print the {phrase} of `{name}` as JSON.",
            f"For `{name}`, calculate the {phrase}. Input: nonempty JSON array of records on stdin. Output JSON.",
            f"From a nonempty JSON list of rows on standard input, find the {phrase} for `{name}`. Write JSON to stdout.",
        )[style]
        head = "import json\nimport sys\n\nrows = json.load(sys.stdin)\n"
        key = f"r['{name}']"
        condition = ""
        if skill == "workflow":
            prompt += (
                " Skip nulls. At least one number remains.",
                " Ignore null values; there is at least one number.",
                " Omit nulls but keep zeros. Some values are numeric.",
            )[style]
            condition = f" if {key} is not None"
        body = f"a = [{key} for r in rows{condition}]\nresult = " + recipe.format(v="a")
        tail = "\nprint(json.dumps(result))\n"
        driver = ""
    program = head + body + tail
    # Names and expressions come only from the fixed local lists above.
    for values in INPUTS:
        data = values
        if skill != "function":
            data = [{name: n} for n in values]
            if skill == "workflow":
                data.insert(len(data) // 2, {name: None})
        verify(
            Example(skill, prompt, program, reference(values), driver=driver),
            json.dumps(data),
        )
    prefix = "# " + prompt + "\n" + head
    return phrase, (prompt, program, prefix, body + tail, prefix, body, tail)


def held_name(name):
    domain, measure = name.split("_")
    left = HELD_DOMAINS[DOMAINS.index(domain)]
    right = HELD_MEASURES[MEASURES.index(measure)]
    return f"{left}_{right}"


def build(output, tok, rounds, validation_rounds):
    rng = random.Random(SEED)
    pool = [f"{a}_{b}" for a in DOMAINS for b in MEASURES if a != b]
    per_round = len(MODES) * (2 * len(SKILLS) + 1)  # One extra name per function.
    if min(rounds, validation_rounds) < 1 or (
        per_round * (rounds + validation_rounds) > len(pool)
    ):
        raise ValueError("Need positive round counts within the distinct name pool")
    rng.shuffle(pool)
    operations = {item[0][0]: item for item in metrics()}
    # Hold out whole operation pairings, not operations. Each skill and mode
    # appears on both sides; no complete identifier or wording template does.
    pairs = list(itertools.combinations(range(len(OPERATIONS)), 2))
    output.mkdir(parents=True, exist_ok=False)
    report = dict(grounding=2, seed=SEED, tokenizer=tok.fingerprint, splits={})
    for split, count in (("train", rounds), ("validation", validation_rounds)):
        valid = split == "validation"
        adjacent = (1, len(OPERATIONS) - 1)
        choices = [p for p in pairs if (p[1] - p[0] in adjacent) == valid]
        rng.shuffle(choices)
        path = output / (split + ".jsonl")
        grids = 0
        with path.open("x", encoding="utf-8") as stream:
            for n, skill, mode in itertools.product(range(count), SKILLS, MODES):
                names = pool.pop(), pool.pop()
                fixed = pool.pop() if skill == "function" else None
                change_fn = mode == "prompt" and n % 2 == 0
                style = 2 if valid else rng.randrange(2)
                pair = choices[grids % len(choices)]
                variants = [(split, names, fixed)]
                if valid:
                    variants.append(
                        (
                            "novel",
                            tuple(held_name(name) for name in names),
                            held_name(fixed) if fixed else None,
                        )
                    )
                for bucket, keys, constant in variants:
                    for name, op in itertools.product(keys, pair):
                        operation = operations[OPERATIONS[op]]
                        phrase, sample = example(
                            skill, name, constant, change_fn, operation, style
                        )
                        request, answer = requests(sample)[MODES.index(mode)]
                        row = dict(
                            grid=f"{bucket}-{grids}",
                            skill=skill,
                            name=name,
                            fixed=constant,
                            operation=OPERATIONS[op],
                            phrase=phrase,
                            request=request,
                            answer=answer,
                        )
                        print(json.dumps(row), file=stream)
                grids += 1
        if valid:
            grids *= 2
        report["splits"][split] = dict(
            rounds=count,
            grids=grids,
            examples=4 * grids,
            identifiers=per_round * count * (2 if valid else 1),
            checks=4 * grids * len(INPUTS),
            sha256=sha256(path),
        )
    write_json(output / "source.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--validation-rounds", type=int, default=4)
    args = parser.parse_args()
    tok = HFTokenizer(args.tokenizer)
    print(build(args.output, tok, args.rounds, args.validation_rounds))


if __name__ == "__main__":
    main()
