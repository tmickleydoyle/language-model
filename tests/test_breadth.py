"""Protect literal copy targets and replays in the broader curriculum."""

import json
from types import SimpleNamespace

import pytest
import torch

from language_model.config import Config
from language_model.model.gpt import GPTLanguageModel
from scripts import (
    grounding,
    prepare_breadth,
    prepare_contexts,
    prepare_grounding,
    span_copy,
)
from scripts import prepare_cleaning as prep
from scripts import train_practice as fit


def test_new_tasks_preserve_grids_and_exclude_reserved_names(
    tmp_path, code_tokenizer, monkeypatch
):
    tok = code_tokenizer
    data = tmp_path / "base"
    base = {
        "functions": [f"fn_base{i:03}" for i in range(20)],
        "fields": [f"base_code{i:03}" for i in range(160)],
    }
    terms = {
        op: [
            f"Perform request {op} with "
            + ("FIRST and SECOND." if op in prep.PAIR_IDS else "FIELD.")
        ]
        for op in prep.CLEAN_OPS
    }
    terms[prep.POLICY] = ["Exclude nulls."]
    monkeypatch.setattr(prep, "collect", lambda *_: (base, ("teacher", "test"), {}))
    monkeypatch.setattr(prep, "review_batches", lambda *_: terms)
    review = tmp_path / "review.json"
    review.write_text(json.dumps(dict(reserved=[], batches=[])))
    prep.build(None, None, review, data, tok, 2, 1)
    groups = prepare_breadth.catalog()
    assert len(groups) == 6 and len(groups["report"]) == 8
    pools = {
        "functions": [f"team_fn{i:03}" for i in range(150)],
        "fields": [f"field_code{i:03}" for i in range(200)],
    }
    monkeypatch.setattr(
        prepare_breadth, "collect", lambda *_: (pools, ("teacher", "test"), {})
    )
    reserved = tmp_path / "reserved.json"
    reserved.write_text(json.dumps(["team_fn001", "field_code009"]))
    path = tmp_path / "more"
    report = prepare_breadth.build(data, None, reserved, path, tok, 2, 1)
    records = []
    rows, splits, _ = fit.read_data(path, tok, 512, records=records)
    targets = grounding.targets(records, rows, splits, tok, attention=True)
    for split, indices in splits.items():
        info = report["splits"][split]
        added = len(indices) - info["replay"]
        assert added == len(groups) * 12 * (1 if split == "validation" else 2)
        assert not any(
            set(json.loads(reserved.read_text()))
            & {records[i]["name"], records[i]["fixed"]}
            for i in indices
        )
        for i in list(indices)[-added:]:
            ids, labels, _ = rows[i]
            actions = span_copy.actions(ids, labels, targets[i])
            assert sum(end - start + 1 for _, start, end in actions) == len(
                targets[i].copies
            )
    with pytest.raises(FileExistsError):
        prepare_breadth.build(data, None, reserved, path, tok, 2, 1)

    monkeypatch.setattr(prepare_contexts, "collect", prepare_breadth.collect)
    monkeypatch.setattr(prepare_contexts, "review_batches", prep.review_batches)
    final = tmp_path / "context"
    course = prepare_contexts.build(
        path, None, None, review, reserved, final, tok, 2, 1
    )
    examples = []
    rows, splits, _ = fit.read_data(final, tok, 1024, records=examples)
    targets = grounding.targets(examples, rows, splits, tok, attention=True)
    for split, indices in splits.items():
        count = course["splits"][split]["schema"]
        assert count == (12 if split == "validation" else 24)
        assert len(indices) == report["splits"][split]["examples"] + count
        for start in range(len(indices) - count, len(indices), 4):
            group = [examples[i] for i in indices[start : start + 4]]
            assert {r["skill"] for r in group} == {"pair", "report"}
            for r in group:
                assert ("groups.setdefault" in r["answer"]) == (r["skill"] == "report")
        for i in indices:
            ids, labels, _ = rows[i]
            actions = span_copy.actions(ids, labels, targets[i])
            assert sum(b - a + 1 for _, a, b in actions) == len(targets[i].copies)
    assert [r["answer"] for r in examples if r["axis"] != "schema"] == [
        r["answer"] for r in records
    ]


def test_streamed_grids_reproduce_one_cached_epoch(
    tmp_path, code_tokenizer, code_tokenizer_dir, monkeypatch
):
    monkeypatch.setattr(fit.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(
        fit.shutil, "disk_usage", lambda _: SimpleNamespace(free=50 * fit.GIB)
    )
    monkeypatch.setattr(
        fit,
        "vm_bytes",
        lambda: {"Pages free": 20 * fit.GIB, "File-backed pages": 0, "Swapouts": 0},
    )
    tok = code_tokenizer
    model = GPTLanguageModel(
        Config(
            vocab_size=tok.vocab_size,
            n_layer=3,
            n_head=2,
            n_kv_head=1,
            n_embd=16,
            ffn_dim=32,
            block_size=512,
            dropout=0.0,
            device="cpu",
        )
    )
    parent = tmp_path / "parent.pth"
    fit.save_checkpoint(
        parent,
        dict(
            model_state_dict=model.state_dict(),
            config=model.config.to_dict(),
            tokenizer=tok.fingerprint,
            step=1,
        ),
    )
    args = SimpleNamespace(
        parent=parent,
        tokenizer=code_tokenizer_dir,
        data=tmp_path / "data",
        output=tmp_path / "cached",
        span_copy=True,
        tail_only=True,
        best_only=True,
        epochs=1,
        resume=False,
        grounding_mix=0.2,
        copy_attention_weight=0.03,
    )
    prepare_grounding.build(args.data, tok, 2, 1)
    fit.run(args)
    cached = fit.load_checkpoint(args.output / "best_tail.pth")
    args.output = tmp_path / "stream"
    args.epochs = None
    args.stream = True
    monkeypatch.setattr(fit, "CHUNK_STEPS", 1)
    monkeypatch.setattr(fit, "VALIDATION_SIZE", 1)
    monkeypatch.setattr(
        fit, "cache_features", lambda *_: pytest.fail("unexpected cache")
    )
    monkeypatch.setattr(
        fit, "validation_cache", lambda *_: pytest.fail("remapped validation indices")
    )
    fit.run(args)
    result = fit.load_checkpoint(args.output / "best_tail.pth")
    history = json.loads((args.output / "metrics.json").read_text())["history"]
    assert (
        len(history) == 1
        and history[0]["validation_examples"] == result["meta"]["validation"]
    )
    assert result["meta"]["whole_pass"] and result["step"] == cached["step"]
    for key, value in cached["tail"].items():
        torch.testing.assert_close(result["tail"][key], value, rtol=2e-4, atol=2e-6)
