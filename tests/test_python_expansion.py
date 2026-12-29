"""Quality gates for untrusted data and locally derived business scripts."""

import ast
import hashlib
import io
import json
import sqlite3
from collections import Counter
from contextlib import closing

import pytest
import torch

from language_model.data.token_dataset import TokenDataset
from scripts import curate_python
from scripts import download_python_data as downloads
from scripts import prepare_business as business
from scripts import prepare_expansion as expansion


def record():
    return dict(
        id="abc",
        input="Write a function to total numeric sales, ignoring returns.",
        output="```python\ndef total(sales):\n    return sum(value for value in sales if value >= 0)\n```",
        average_test_score="1.0",
        tests_execution_status=json.dumps(["pass"] * 5),
        llm_judgement=json.dumps(
            {
                key: {"score": 5}
                for key in ("requirement_conformance", "logical_correctness")
            }
        ),
        unit_tests=json.dumps([f"assert total([{n}, -5]) == {n}" for n in range(5)]),
    )


def test_filter_preserves_evidence_and_checks_actual_target():
    row = record()
    result = expansion.candidate(row, Counter())
    assert (
        result["id"] == "abc"
        and result["topic"] == "analytics"
        and result["checks"] == 5
    )
    for test in [
        "assert total([0, -5]) == 0",
        "assert other([9]) == 9",
        "assert True",
        "assert total([9]) == total([9])",
        "assert total(a) == 9",
    ]:
        tests = json.loads(row["unit_tests"])
        tests[-1] = test
        assert (
            expansion.candidate(dict(row, unit_tests=json.dumps(tests)), Counter())
            is None
        )
    assert (
        expansion.candidate(dict(row, tests_execution_status='["pass"]'), Counter())
        is None
    )


@pytest.mark.parametrize(
    "statement",
    [
        "import os",
        "import urllib.request",
        "import pathlib",
        'open("file","w")',
        "import random",
        "from math import *",
    ],
)
def test_filter_rejects_unwanted_io_and_nondeterminism(statement):
    row = record()
    row["output"] = row["output"].replace("    return", f"    {statement}\n    return")
    assert not expansion.candidate(row, Counter())


def test_excludes_previous_prompts_and_shapes_across_modes(tmp_path):
    screen = expansion.Screen()
    p = tmp_path / "dataset.jsonl"
    item = expansion.candidate(record(), Counter())
    p.write_text(json.dumps(dict(item, mode="infill")) + "\n")
    screen.reserve(p)
    alias = (
        item["code"]
        .replace("sales", "numbers")
        .replace("total", "other")
        .replace("0", "11")
    )
    assert expansion.shape(ast.parse(alias)) in screen.shapes
    assert expansion.instruction_key("  " + item["prompt"].upper()) in screen.prompts
    key = tmp_path / "questions.json"
    key.write_text(
        json.dumps(
            [
                dict(
                    prompt="Sum these numbers.",
                    prefix="print(",
                    middle="sum",
                    suffix="(a))",
                )
            ]
        )
    )
    screen.reserve(key)
    assert expansion.shape(ast.parse("print(sum(b))")) in screen.shapes


def test_curating_collections_excludes_scalar_discount_and_cosmetic_variations():
    r = record()
    item = expansion.candidate(r, Counter())
    assert curate_python.collection_task(
        "Report a list of sales.", ast.parse(item["code"])
    )
    assert not curate_python.collection_task(
        "Calculate a discount given a price.", ast.parse("x = cost * rate")
    )
    assert not curate_python.collection_task(
        "Find the discount per item in a list.", ast.parse("x = cost * rate")
    )
    assert curate_python.task_key(
        "Find the top 5 `values`.\nExample 1: [1]"
    ) == curate_python.task_key("Find the top 3 `scores`.\nSample: [2]")
    assert curate_python.family(ast.parse("def report_v2(xs): return xs")) == "report"


def test_curating_keeps_validation_separate_and_limits_families(tmp_path):
    rows = {"train": [], "validation": []}
    for i in range(1, 200):
        code = "def report(xs):\n    return " + ("sum(xs) + " * i) + "1\n"
        group = expansion.shape(ast.parse(code))
        split = "validation" if int(group[:8], 16) % 20 == 0 else "train"
        rows[split].append(
            dict(
                code=code,
                prompt="Analyze a list of sales " + chr(1000 + i),
                group=group,
                topic="analytics",
            )
        )
        if len(rows["train"]) > 10 and rows["validation"]:
            break
    assert len(rows["train"]) > 10 and rows["validation"]
    for folder in ["business", "analytics", "python"]:
        (tmp_path / folder).mkdir()
        for split, data in rows.items():
            content = (
                "".join(json.dumps(row) + "\n" for row in data)
                if folder == "analytics"
                else ""
            )
            (tmp_path / folder / f"{split}.jsonl").write_text(content)
    counts = Counter()
    result = list(curate_python.curated_rows(tmp_path, tmp_path, counts))
    assert len(result) == 10 and counts["function_in_train"] == len(rows["validation"])
    assert counts["repeated_task"] == len(rows["train"]) - 10


def test_pinned_download_never_replaces_a_corrupt_input(tmp_path, monkeypatch):
    path = tmp_path / "sample.parquet"
    monkeypatch.setattr(
        downloads.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"abc")
    )
    monkeypatch.setattr(
        downloads.shutil,
        "disk_usage",
        lambda _: type("Disk", (), {"free": 50 * 1024**3})(),
    )
    digest = hashlib.sha256(b"abc").hexdigest()
    downloads.download("unused", path, 3, digest)
    assert path.read_bytes() == b"abc"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        downloads.download("unused", path, 3, digest)
    assert path.read_bytes() == b"bad"


@pytest.mark.parametrize(
    "query",
    [
        "SELECT total FROM accounts",
        "SELECT SUM(x) FROM t; DELETE FROM t",
        "SELECT DISTINCT name FROM t",
        "SELECT a, SUM(x) FROM t GROUP BY b",
        "SELECT a, COUNT(*) FROM t",
        "SELECT SUM(*) FROM t",
        "SELECT SUM(x) FROM t WHERE x = 2",
        "SELECT AVG(x) FROM t WHERE a=1 OR b=2",
        "SELECT AVG(x) FROM t WHERE a = 0; --",
        "SELECT COUNT(*) FROM t WHERE a=some_call()",
        "SELECT SUM(x) FROM t WHERE title='unsafe' || code",
        "SELECT MAX(x) FROM t WHERE a = 1 AND b = 2 AND c = 3",
        "SELECT SUM(x) FROM t WHERE value IN (SELECT value FROM b)",
    ],
)
def test_only_closed_query_grammar_is_accepted(query):
    assert business.parse_query(query) is None


@pytest.mark.parametrize(
    "condition",
    [
        "state='CA'",
        "state <> 'NY'",
        "units >= 0",
        "units <= -1",
        "units > 5.2",
        "units < 10",
        "units != 5",
    ],
)
def test_comparison_boundaries_and_mixed_groups(condition):
    q = business.parse_query(
        "SELECT region, SUM(price*quantity) AS total FROM sales WHERE "
        + condition
        + " AND discount=1 GROUP BY region;"
    )
    assert q is not None
    prompt, code = business.script(q)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE observations(g,x,y,f0,f1)")
        for rows, expected in zip(
            business.fixtures(q),
            [{}, {"south": -5}, {"north": 9, "south": -5, "01": 3}, {}],
            strict=True,
        ):
            assert business.expected(db, q, rows) == expected
            business.verify(
                business.Example("business", prompt, code, expected), json.dumps(rows)
            )


def test_join_preserves_duplicate_matches_and_excludes_unknowns():
    statement = (
        "SELECT t.region, SUM(s.amount) AS total FROM sales s "
        "INNER JOIN teams t ON t.id = s.owner GROUP BY t.region;"
    )
    task = business.join_task(statement)
    assert task and task[2:] == (
        "teams",
        "id",
        "region",
        "sales",
        "owner",
        "amount",
        "SUM",
    )
    inputs = {
        "teams": [{"id": "1", "region": "north"}] * 2,
        "sales": [{"owner": "1", "amount": 4}, {"owner": "9", "amount": 100}],
    }
    business.verify(
        business.Example("business", *task[:2], {"north": 8}), json.dumps(inputs)
    )
    for bad in ["LEFT JOIN", "OUTER JOIN", "FULL JOIN"]:
        assert business.join_task(statement.replace("INNER JOIN", bad)) is None
    assert business.join_task(statement.replace("s.owner", "s.amount")) is None
    assert business.join_task(statement.replace("s.owner", "z.owner")) is None
    assert business.join_task(statement + " DELETE FROM teams") is None


def test_empty_counts_and_empty_averages_are_different():
    for op, expected in [
        ("AVG(cost)", None),
        ("COUNT(DISTINCT vendor)", 0),
        ("MAX(cost)", None),
    ]:
        q = business.parse_query(f"SELECT {op} FROM invoices")
        prompt, code = business.script(q)
        business.verify(business.Example("business", prompt, code, expected), "[]")


def test_packed_data_keeps_related_programs_in_one_split(code_tokenizer, tmp_path):
    rows = []
    for i in range(60):
        group = f"{i % 2:08x}"
        rows.append(
            dict(
                id=i,
                group=group,
                topic="analytics",
                prompt=f"Add {i} to a measure.",
                code=f"def add_{i}(value):\n    return value + {i}\n",
            )
        )
    root = tmp_path / "new"
    counts = Counter()
    expansion.pack(
        root,
        code_tokenizer,
        rows + rows,
        expansion.Screen(),
        counts,
        ("analytics",),
        {},
        shape_limit=50,
    )
    assert counts["duplicate_or_held_out"] == 60
    assert counts["analytics_train"] == counts["analytics_val"] == 30
    for split, fn, group in [
        ("val", "validation", "00000000"),
        ("train", "train", "00000001"),
    ]:
        records = (root / "analytics" / (fn + ".jsonl")).read_text().splitlines()
        assert {json.loads(r)["group"] for r in records} == {group}
        dataset = TokenDataset(root / "analytics/tokens", split, 256)
        x, y = dataset.get_batch(2, torch.device("cpu"))
        assert (x >= 0).all() and (y == -100).any() and (y >= 0).any()
    with pytest.raises(FileExistsError):
        expansion.pack(
            root,
            code_tokenizer,
            rows,
            expansion.Screen(),
            Counter(),
            ("analytics",),
            {},
        )
