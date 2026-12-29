"""Check local operation contrasts, held-out grids and the exact agent protocol."""

import ast
import json

import pytest

from scripts import grounding, prepare_formats, prepare_operations, train_practice
from scripts.download_python_data import sha256
from scripts.prepare_tool_calls import OPERATIONS
from scripts.serve_analyst import from_script, single_statistic


def test_review_pins_queries_and_placeholders(tmp_path):
    request = tmp_path / "000.request.json"
    request.write_text(json.dumps(dict(model="teacher")))
    record = tmp_path / "000.json"

    def approval(phrase):
        record.write_text(
            json.dumps(
                dict(
                    index=0,
                    model="teacher",
                    digest="model",
                    request_sha256=sha256(request),
                    done_reason="stop",
                    response=json.dumps(dict(queries=[phrase])),
                )
            )
        )
        return [dict(index=0, sha256=sha256(record), slots=[0])]

    teacher = ("teacher", "model")
    pin = approval("Compute sum of FIELD.")
    bad = approval("Calculate sum for FIELD and FIELD.")
    with pytest.raises(ValueError, match="Unreviewed"):
        prepare_operations.reviewed(tmp_path, pin, teacher, set())
    with pytest.raises(ValueError, match="Invalid reviewed request"):
        prepare_operations.reviewed(tmp_path, bad, teacher, set())
    request.write_text("{}")
    with pytest.raises(ValueError, match="Changed operation"):
        prepare_operations.reviewed(tmp_path, bad, teacher, set())


@pytest.mark.parametrize("op,idx", enumerate(prepare_operations.BRIDGE))
def test_agent_scaffold_matches_original_host(op, idx):
    source, checks = prepare_operations.bridge(op)
    assert checks == 5
    assert single_statistic(ast.parse(source), "field1") == OPERATIONS[idx]

    def generate(req):
        assert (
            req["prompt"] == "Calculate this for `field1`." + prepare_operations.SUFFIX
        )
        return source

    result = from_script("Calculate this for `new_measure`.", generate)
    assert result["arguments"] == dict(column="new_measure", operation=OPERATIONS[idx])


def test_train_only_schema_and_checked_recipes(tmp_path, code_tokenizer, monkeypatch):
    prep = prepare_operations
    words = {
        i: [f"Take {i} variant {j} of FIELD." for j in range(7)] for i in range(23)
    }
    for i in prep.PAIR_IDS:
        words[i] = [f"Take {i} variant {j} of FIRST with SECOND." for j in range(7)]
    pools = {
        "functions": [f"my_func{i:03}" for i in range(90)],
        "fields": [f"my_col{i:03}" for i in range(150)],
    }
    monkeypatch.setattr(prep, "collect", lambda *_: (pools, ("test", "model"), {}))
    monkeypatch.setattr(prep, "reviewed", lambda *_: words)
    review = tmp_path / "review.json"
    review.write_text(json.dumps(dict(blocked=[], reserved=[], batches=[])))
    dest = tmp_path / "grid"
    report = prep.build(None, None, review, dest, code_tokenizer, 2, 1)
    assert report["splits"]["train"]["checks"] == 504
    records = []
    rows, splits, _ = train_practice.read_data(
        dest, code_tokenizer, 512, records=records
    )
    with pytest.raises(ValueError, match="Repeated identifier"):
        grounding.targets(records, rows, splits, code_tokenizer)
    focus = grounding.targets(records, rows, splits, code_tokenizer, repeat_train=True)
    assert len(focus) == 180
    formatted = tmp_path / "formatted"
    changed = prepare_formats.build(dest, formatted)
    assert changed["splits"]["train"]["ranks"] == 4
    assert changed["splits"]["train"]["cuts"] == 4
    updated = []
    x, parts, _ = train_practice.read_data(
        formatted, code_tokenizer, 512, records=updated
    )
    assert (
        len(
            grounding.targets(
                updated, x, parts, code_tokenizer, attention=True, repeat_train=True
            )
        )
        == 180
    )
    for before, after in zip(records, updated, strict=True):
        if after["operation"] > 30:
            assert single_statistic(ast.parse(after["answer"]), after["name"]) is None
        if after["skill"] != "bridge":
            assert after["answer"] == before["answer"]
            assert after["operation"] == before["operation"]

    valid = splits["validation"].start
    name = records[valid]["name"]
    for row in records[valid : valid + 4]:
        if row["name"] == name:
            row["name"] = "field1"
    with pytest.raises(ValueError, match="Repeated identifier"):
        grounding.targets(records, rows, splits, code_tokenizer, repeat_train=True)
