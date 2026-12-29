"""Offline integrity checks for the two-stage analyst curriculum."""

import collections
import hashlib
import json
from unittest.mock import Mock

import pytest

from scripts import distill_workflows as flow
from scripts import prepare_tool_calls as routing


def cache(path, payload, rows):
    flow.write_json(path.with_suffix(".request"), payload)
    flow.write_json(
        path,
        dict(
            model=payload["model"],
            finish="stop",
            request_sha256=hashlib.sha256(json.dumps(payload).encode()).hexdigest(),
            content=json.dumps(dict(answers=rows)),
            usage=dict(
                prompt_tokens=100, prompt_cache_hit_tokens=20, completion_tokens=150
            ),
        ),
    )


def test_budget_is_cumulative_and_never_retries_unknown_charge(tmp_path, monkeypatch):
    send = Mock(side_effect=lambda p, b: cache(p, b, []))
    monkeypatch.setattr(flow, "cached_response", send)
    for size, cents in [(0, 1), (1, 0), (1, 1), (8001, 200), (2, 3301)]:
        with pytest.raises(ValueError):
            flow.apply_budget(tmp_path, "pro", size, flow.request, cents)
    with pytest.raises(ValueError):
        flow.review(tmp_path, [{}], 741)
    send.assert_not_called()
    n, used = flow.apply_budget(tmp_path, "pro", 2, flow.request, 3)
    assert (n, used) == (2, 2 * (80 * 1320 + 20 * 44 + 150 * 3960))
    assert flow.apply_budget(tmp_path, "pro", 2, flow.request, 3) == (n, used)
    assert send.call_count == 2
    path = tmp_path / "pro" / "00002.request"
    path.write_text("{}")
    with pytest.raises(ValueError, match="Unresolved"):
        flow.apply_budget(tmp_path, "pro", 3, flow.request, 30)
    assert send.call_count == 2


def test_quarantined_timeout_is_never_sent_again(tmp_path, monkeypatch):
    directory = tmp_path / "pro"
    directory.mkdir()
    marker = directory / "00000.request"
    payload = flow.request(0)
    flow.write_json(marker, payload)
    flow.write_json(
        tmp_path / "unsettled.json", {"pro": {"00000": flow.sha256(marker)}}
    )
    send = Mock(side_effect=lambda p, b: cache(p, b, []))
    monkeypatch.setattr(flow, "cached_response", send)
    n, used = flow.apply_budget(tmp_path, "pro", 2, flow.request, 5)
    assert n == 2 and used == flow.reserve(payload) + 80 * 1320 + 20 * 44 + 150 * 3960
    send.assert_called_once_with(directory / "00001.json", flow.request(1))
    assert flow.usage(tmp_path)["pro"]["peak_usd"] == used / 1e9
    stats = collections.Counter()
    assert not flow.candidates(tmp_path, stats)
    assert stats["uncertain"] == flow.BATCH
    marker.write_text("{}")
    with pytest.raises(ValueError, match="Unresolved"):
        flow.count(directory)


def test_reservation_and_stop_file(tmp_path, monkeypatch):
    payload = flow.request(42)
    amount = flow.reserve(payload)
    assert (
        amount
        == (len(json.dumps(payload).encode()) + 1024) * 1320
        + payload["max_tokens"] * 3960
    )
    with pytest.raises(ValueError):
        flow.charge(dict(usage=dict(prompt_tokens=20, completion_tokens=1801)), payload)
    (tmp_path / "STOP").touch()
    send = Mock()
    monkeypatch.setattr(flow, "cached_response", send)
    with pytest.raises(InterruptedError):
        flow.apply_budget(tmp_path, "pro", 1, flow.request, 10)
    send.assert_not_called()


def test_stage_checks_and_entire_combinations_excluded():
    assert not set(flow.TASKS) & flow.HOLDOUT
    assert flow.VALIDATION_PAIRS < set(flow.TASKS)
    assert len(flow.HOLDOUT) == 16
    assert all(
        (i, j) in flow.TASKS for n in [0, 6, 55, 7999] for i, j, *_ in flow.plan(n)
    )
    assert flow.verify_recipes() > 6000
    allowed = flow.METRICS[0][2:]
    assert flow.expression("result=sum(v)", "result", allowed) == "sum(v)"
    for attempt in [
        "sum(a)",
        "v=sum(v)",
        "sum(v) or eval(x)",
        "result=sum(v); run()",
        "result=sum(v) #",
        "bad(",
    ]:
        assert flow.expression(attempt, "result", allowed) is None
    assert (
        flow.question(
            "Find the total of field2 and field1 for each row.", ["a", "b"], False
        )
        is None
    )
    assert flow.question("Do not use field1 in a flat list task.", ["a"], True) is None
    assert flow.question(
        "For this store sum each total minus the refunds.", ["total", "refunds"], False
    ).endswith(
        "Columns: "
        + chr(96)
        + "field1"
        + chr(96)
        + " (total), "
        + chr(96)
        + "field2"
        + chr(96)
        + " (refunds)."
    )


def test_blind_review_binds_payload_and_rejects_bad_choices(tmp_path):
    directory = tmp_path / "critic"
    directory.mkdir()
    rows = [
        dict(text="one", i=1, j=3, flat=True, prep="secret_expression"),
        dict(text="two", i=3, j=5, flat=False),
    ]
    body = flow.judgment(rows)
    assert "secret_expression" not in json.dumps(body)
    cache(directory / "00000.json", body, [[0, 1, 3], [1, 3, 4]])
    stats = collections.Counter()
    assert list(flow.accepted(tmp_path, rows, stats)) == rows[:1]
    assert stats["semantic_rejection"] == 1
    rows[0]["text"] = "changed"
    with pytest.raises(ValueError, match="Changed teacher"):
        list(flow.accepted(tmp_path, rows, stats))


def test_build_all_modes_and_repeat_offline(tmp_path, monkeypatch, code_tokenizer_dir):
    task = (0, 2, "sales", ["settled"], False)
    hold = (3, 2, "returns", ["adjustment"], False)
    monkeypatch.setattr(
        flow, "plan", lambda index: [task if index == 0 else hold] * flow.BATCH
    )
    monkeypatch.setattr(flow, "verify_recipes", lambda: 100)
    (tmp_path / "pro").mkdir()
    (tmp_path / "critic").mkdir()
    rows = [
        [
            i,
            f"Find the average of settled values in daily batch {i} after excluding any nulls.",
            flow.PREP[0][2],
            flow.METRICS[2][2],
        ]
        for i in range(flow.BATCH)
    ]
    rows[-1][2] = "[run(x) for x in a]"
    cache(tmp_path / "pro" / "00000.json", flow.request(0), rows)
    others = [
        [
            i,
            f"Average the strictly negative changes in weekly batch {i}, or null for none.",
            flow.PREP[3][2],
            flow.METRICS[2][2],
        ]
        for i in range(6)
    ]
    others += [[i, "invalid", "foo", "bar"] for i in range(6, flow.BATCH)]
    cache(tmp_path / "pro" / "00001.json", flow.request(1), others)
    sample = flow.candidates(tmp_path, collections.Counter())
    assert len(sample) == flow.BATCH - 1 + 6
    for k, offset in enumerate(range(0, len(sample), flow.REVIEW_SIZE)):
        batch = sample[offset : offset + flow.REVIEW_SIZE]
        cache(
            tmp_path / "critic" / f"{k:05}.json",
            flow.judgment(batch),
            [[n, r["i"], r["j"]] for n, r in enumerate(batch)],
        )
    frozen = tmp_path / "quiz.json"
    flow.write_json(frozen, [dict(request=flow.render(sample[0], "prompt", 1)[0])])
    for folder in ("data", "repeat"):
        flow.build(tmp_path, tmp_path / folder, code_tokenizer_dir, [frozen], None)
    for name in ("source.json", "train.jsonl", "validation.jsonl"):
        assert (tmp_path / "data" / name).read_bytes() == (
            tmp_path / "repeat" / name
        ).read_bytes()
    report = json.loads((tmp_path / "data" / "source.json").read_text())
    assert report["counts"]["overlap"] == 1
    assert report["counts"]["preparation_rejected"] == 7
    assert report["splits"]["train"]["rows"] == 10
    assert report["splits"]["validation"]["rows"] == 6
    for name, skill in [("train", "0:2"), ("validation", "3:2")]:
        assert {
            r["skill"]
            for r in map(
                json.loads,
                (tmp_path / "data" / f"{name}.jsonl").read_text().splitlines(),
            )
        } == {skill}
    for n in (0, 1, 2):
        for mode in ("prompt", "prefix", "infill"):
            req, answer = flow.render(sample[1], mode, n)
            code = req.get("prefix", "") + answer + req.get("suffix", "")
            if mode != "prompt":
                code = code.split("\n", 1)[1]
            assert code == "".join(
                flow.parts(0, False, sample[1]["prep"], sample[1]["metric"])
            )


def test_ordinary_training_only_and_real_cursors(tmp_path, code_tokenizer):
    path = tmp_path / "python" / "train.jsonl"
    path.parent.mkdir()
    rows = []
    for mode, expression in [
        ("prompt", "xs[::-1]"),
        ("prefix", "sum(xs)"),
        ("infill", "len(set(xs))"),
        ("infill", "min(xs)"),
    ]:
        name = f"task{len(rows)}"
        code = f"def {name}(xs):\n    return {expression}\n"
        group = flow.shape(flow.ast.parse(code))
        if int(group[:8], 16) % 20 == 0:
            code = code.replace("    return", "    xs=list(xs)\n    return")
            group = flow.shape(flow.ast.parse(code))
        assert int(group[:8], 16) % 20
        rows.append(
            dict(
                id=name,
                family=name,
                code=code,
                group=group,
                mode=mode,
                checks=6,
                origin="nvidia",
                prompt=f"Write a Python function {name}(xs) on a list of submitted items.",
            )
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    flow.write_json(
        tmp_path / "source.json",
        dict(
            tokenizer=code_tokenizer.fingerprint,
            hashes={"python/train.jsonl": flow.sha256(path)},
        ),
    )
    records = list(flow.ordinary(tmp_path, code_tokenizer, set(), {"task3"}))
    assert len(records) == 3
    for original, row in zip(rows[:3], records, strict=True):
        r = row["request"]
        code = r.get("prefix", "") + row["answer"] + r.get("suffix", "")
        assert flow.ast.dump(flow.ast.parse(code)) == flow.ast.dump(
            flow.ast.parse(original["code"])
        )
        if original["mode"] != "prompt":
            assert "def " in r["prefix"]
        if original["mode"] == "infill":
            assert r["suffix"]
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="source changed"):
        list(flow.ordinary(tmp_path, code_tokenizer, set(), set()))


def test_teacher_tool_checks_column_intent_and_call(tmp_path):
    directory = tmp_path / "tools"
    directory.mkdir()
    rows = []
    for idx, (label, _, _) in enumerate(routing.tool_plan(0)):
        fn = routing.decision(label)
        q = {
            "describe_dataset": "What fields are available in my sales data?",
            "python": "Write Python to extract all account identifiers.",
            "clarify": "Compare the rates in the first month with last year.",
            "sum": "What is the minimum of field1?",
            "max": "What is the maximum of field2?",
            "missing": "Fill the missing entries of field1 with zero.",
        }.get(label, "Count the " + label + " values for field1 in our file.")
        if label == "min":
            fn["arguments"]["operation"] = "max"
        rows.append([idx, q, fn["name"], fn["arguments"]])
    cache(directory / "00000.json", routing.teacher_request(0), rows)
    stats = collections.Counter()
    items = list(routing.teacher_examples(tmp_path, stats))
    assert len(items) == 8 and stats["rejected"] == 4
    assert {y for x, y in items} == {
        "describe_dataset",
        "python",
        "clarify",
        "mean",
        "median",
        "distinct",
        "negative",
    }
    assert stats["peak_nano_usd"] == 80 * 1320 + 20 * 44 + 150 * 3960
