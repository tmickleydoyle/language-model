"""Offline tests: neither teacher nor any candidate program runs here."""

import json
from collections import Counter
from unittest.mock import Mock

import pytest

from scripts import refine_functions as fn
from scripts.distill_analyst import write_json


def example(name, group):
    return dict(
        id=name,
        skill="python",
        group=group,
        topic="analytics",
        request=dict(
            mode="prompt",
            prompt=f"Write a Python function {name}(items). Return the number of items.",
        ),
        answer=f"def {name}(items):\n    return len(items)\n",
    )


def test_unpinned_candidates_and_mismatched_review_are_not_purchased(
    tmp_path, monkeypatch
):
    (tmp_path / "functions").mkdir()
    file = tmp_path / "functions/candidates.jsonl"
    file.write_text(json.dumps(example("length", "a")) + "\n")
    send = Mock()
    monkeypatch.setattr(fn, "apply_budget", send)
    monkeypatch.setattr(fn, "manifest", lambda *_: {"usage": {}})
    with pytest.raises(ValueError, match="ledger"):
        fn.purchase(tmp_path, "pro", 20)
    monkeypatch.setattr(fn, "ledger", lambda *_: {})
    for stage in ["pro", "critic"]:
        for amount in [0, fn.CAP_CENTS[stage] + 1]:
            with pytest.raises(ValueError, match="stage limit"):
                fn.purchase(tmp_path, stage, amount)
        with pytest.raises(ValueError, match="Unrecognized"):
            fn.purchase(tmp_path, stage, 10)
    send.assert_not_called()


def test_original_and_new_costs_share_the_same_cap(tmp_path, monkeypatch):
    prior = {"pro": {"peak_usd": 25}, "critic": {"peak_usd": 1}}
    extra = {k: {"peak_usd": amount / 100} for k, amount in fn.CAP_CENTS.items()}
    monkeypatch.setattr(
        fn, "usage", lambda folder: prior if folder == tmp_path else extra
    )
    meta = dict(usage=prior)
    assert fn.ledger(tmp_path, meta) == extra
    extra["pro"]["peak_usd"] += 1e-9
    with pytest.raises(ValueError, match="cumulative"):
        fn.ledger(tmp_path, meta)
    extra["pro"]["peak_usd"] = 0
    prior["pro"]["peak_usd"] = 39
    with pytest.raises(ValueError, match="cumulative"):
        fn.ledger(tmp_path, meta)


def test_new_functions_exclude_old_families_and_quiz_names(tmp_path, monkeypatch):
    def source(*args, topic, **kwargs):
        if topic == "analytics":
            yield example("size", "newshape")
            yield example("unseen", "oldshape")
            yield example("first", "newshape")
            yield example("private", "other")
        else:
            yield example("second", "newshape")
            yield example("first", "other")
            yield example("third", "other")

    path = tmp_path / "quiz.json"
    write_json(path, [example("private", "reserved")])
    monkeypatch.setattr(fn, "manifest", lambda *_: {})
    monkeypatch.setattr(fn, "records", lambda *_: [example("size", "oldshape")])
    monkeypatch.setattr(fn, "ordinary", source)
    meta = dict(parent="hash", excluded=[fn.sha256(path)])
    rows = list(fn.select(None, None, meta, None, [path]))
    assert [r["id"] for r in rows] == ["first", "third"]
    assert [r["topic"] for r in rows] == ["analytics", "python"]
    with pytest.raises(ValueError, match="held-out"):
        list(fn.select(None, None, meta, None, []))


def test_both_stages_skip_sensitive_examples(tmp_path, monkeypatch):
    good = example("length", "a")
    bad = example("login", "b")
    path = tmp_path / "functions/candidates.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(r) + "\n" for r in [good, bad]))
    monkeypatch.setattr(fn, "CANDIDATES", fn.sha256(path))
    assert fn.candidates(tmp_path) == [good]
    monkeypatch.setattr(fn.refine, "proposals", lambda *_: [good, bad])
    stats = Counter()
    assert list(fn.proposals(path.parent, [good], stats)) == [good]
    assert stats["excluded_topic"] == 1


def test_mix_only_appends_approved_unique_rows(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    splits = {}
    for split in ["train", "validation"]:
        file = data / (split + ".jsonl")
        file.write_text(json.dumps(example(split, split)) + "\n")
        splits[split] = dict(rows=1, sha256=fn.sha256(file))
    meta = dict(
        splits=splits,
        seed=1,
        excluded=[],
        column_aliases=True,
        tokenizer="demo",
        usage={},
    )
    write_json(data / "source.json", meta)
    monkeypatch.setattr(fn, "MIX", fn.sha256(data / "source.json"))
    new = example("size", "b")
    items = [
        example("train", "a"),
        new,
        new,
        example("validation", "c"),
        example("reject", "d"),
    ]
    monkeypatch.setattr(fn, "candidates", lambda *_: items)
    monkeypatch.setattr(fn, "ledger", lambda *_: {})
    monkeypatch.setattr(fn.refine, "proposals", lambda *_: items)
    monkeypatch.setattr(fn.refine, "verified", lambda *_: items[:-1])
    out = tmp_path / "output"
    fn.build(tmp_path, out, [])
    assert (data / "validation.jsonl").read_bytes() == (
        out / "validation.jsonl"
    ).read_bytes()
    assert (out / "train.jsonl").read_bytes() == (data / "train.jsonl").read_bytes() + (
        json.dumps(new) + "\n"
    ).encode()
    updated = json.loads((out / "source.json").read_text())
    assert updated["splits"]["train"]["rows"] == 2
    assert updated["additions"]["duplicate"] == 3
    with pytest.raises(FileExistsError):
        fn.build(tmp_path, out, [])
