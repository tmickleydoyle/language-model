import json
import random
from collections import Counter

import pytest

from scripts.download_python_data import sha256
from scripts.prepare_ollama_tools import (
    COUNTS,
    DECLINE,
    FIELD,
    TERMS,
    build,
    normalize,
    samples,
)


def test_tool_choices_require_availability_and_never_include_data():
    held = normalize(
        "What is the median and max of "
        + chr(96)
        + "wait_minutes"
        + chr(96)
        + " across all rows?"
    )
    examples = samples(random.Random(7319), 10, {held})
    assert Counter(x["kind"] for x in examples) == dict(
        single=400, pair=400, schema=80, unsupported=200, unavailable=100
    )
    assert len({x["request"]["prompt"] for x in examples}) == len(examples)
    for row in examples:
        header, text = row["request"]["prompt"].split(chr(10))
        assert normalize(text) != held
        if row["kind"] in ("unsupported", "unavailable"):
            assert row["answer"] == DECLINE
            continue
        call = json.loads(row["answer"])
        assert call["name"] in header.removeprefix("Tools: ").split(", ")
        if row["kind"] == "schema":
            assert call == {"name": "describe_dataset", "arguments": {}}
        else:
            assert call["name"] == "column_stats" and set(call["arguments"]) == {
                "operations"
            }
            ops = call["arguments"]["operations"]
            assert len(ops) == len(set(ops)) == 1 + (row["kind"] == "pair")
            assert text.count(FIELD) == 1
            for op in ops:
                assert op in TERMS or (row["kind"] == "single" and op in COUNTS)
                assert any(
                    phrase in text
                    for phrase in (*TERMS.get(op, ()), *COUNTS.get(op, ()), op)
                )


def test_tool_data_is_separate_from_validation_and_pinned_replay(tmp_path):
    held = tmp_path / "test.json"
    held.write_text(json.dumps([{"prompt": "Compute the mean of " + FIELD + "?"}]))
    meta = dict(tokenizer="example", splits={})
    for split, n in [("train", 120), ("validation", 12)]:
        file = tmp_path / (split + ".jsonl")
        file.write_text(
            "".join(
                json.dumps(
                    dict(
                        request=dict(mode="prompt", prompt=split + str(i)),
                        answer="print(1)",
                    )
                )
                + chr(10)
                for i in range(n)
            )
        )
        meta["splits"][split] = dict(sha256=sha256(file))
    (tmp_path / "source.json").write_text(json.dumps(meta))
    dest = tmp_path / "tools"
    report = build(dest, tmp_path, held)
    assert report["excluded"] == sha256(held)
    seen = {normalize("Compute the mean of " + FIELD + "?")}
    for split in ["validation", "train"]:
        file = dest / (split + ".jsonl")
        assert sha256(file) == report["splits"][split]["sha256"]
        rows = list(map(json.loads, file.read_text().splitlines()))
        questions = {
            normalize(r["request"]["prompt"].partition(chr(10))[-1])
            for r in rows
            if r["kind"] != "python"
        }
        assert not questions & seen
        seen.update(questions)
    challenge = tmp_path / "new.json"
    challenge.write_text(json.dumps([{"prompt": "New unseen holdout"}]))
    focused = tmp_path / "second"
    second = build(focused, dest, held, challenge)
    assert second["challenge"] == sha256(challenge)
    for split, n in [("train", 400), ("validation", 40)]:
        rows = list(
            map(json.loads, (focused / (split + ".jsonl")).read_text().splitlines())
        )
        negative = [r for r in rows if r["kind"] == "contrast"]
        assert len(negative) == n
        assert all(r["answer"] == DECLINE for r in negative)
        assert (
            not {
                normalize(r["request"]["prompt"].split(chr(10), 1)[1]) for r in negative
            }
            & seen
        )
    challenge.write_text(json.dumps([{"prompt": next(iter(questions))}]))
    with pytest.raises(ValueError, match="overlaps"):
        build(tmp_path / "overlap", dest, held, challenge)
    with pytest.raises(FileExistsError):
        build(dest, tmp_path, held)
    (tmp_path / "train.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="Replay changed"):
        build(tmp_path / "other", tmp_path, held)
