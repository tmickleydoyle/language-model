"""Tiny routing-head fixtures. No external calls or arbitrary code execution."""

import hashlib
import json
from collections import Counter
from unittest.mock import Mock

import pytest
import torch

from scripts import distill_tool_pairs as pairs
from scripts import train_tool_head as head
from scripts.prepare_tool_calls import ROUTE, decision, normalized


def test_padding_and_batching_leave_predictions_unchanged():
    table = torch.randn(50, 24)
    model = head.ToolHead(24).eval()
    expected = model(table, torch.tensor([[2, 0, 4]]))
    got = model(table, torch.tensor([[2, 0, 4, -1, -1], [10, 20, 1, 45, 12]]))
    torch.testing.assert_close(expected[0], got[0])
    before = table.clone()
    old = model.project.weight.detach().clone()
    rows = [(torch.tensor([2, 0, 4]), 1)] * (head.BATCH + 1)
    result = head.epoch(
        model, table, rows, lambda: None, torch.optim.AdamW(model.parameters())
    )
    assert result["rows"] == head.BATCH + 1
    assert torch.equal(table, before) and not torch.equal(old, model.project.weight)


def test_head_rejects_duplicate_splits_and_unsupported_weights(
    tmp_path, code_tokenizer
):
    t = code_tokenizer
    state = dict(
        tokenizer=t.fingerprint,
        config=dict(n_embd=24, tie_embeddings=True),
        model_state_dict={"token_embedding.weight": torch.randn(t.vocab_size, 24)},
    )
    parent = tmp_path / "parent.pth"
    torch.save(state, parent)
    table = head.embedding(parent, t)
    assert not table.requires_grad and table.shape == (t.vocab_size, 24)
    torch.save(dict(state, imported_from="another model"), parent)
    with pytest.raises(ValueError, match="scratch"):
        head.embedding(parent, t)
    splits = {}
    for split, text in [("train", "Total cost?"), ("validation", "Total COST!")]:
        path = tmp_path / (split + ".jsonl")
        row = dict(
            request=dict(prompt=ROUTE + text), answer=json.dumps(decision("clarify"))
        )
        path.write_text(json.dumps(row) + "\n")
        splits[split] = dict(rows=1, sha256=pairs.sha256(path))
    pairs.write_json(
        tmp_path / "source.json",
        dict(splits=splits, tool_prompt=ROUTE, tokenizer=t.fingerprint),
    )
    with pytest.raises(ValueError, match="Repeated"):
        head.dataset(tmp_path, t)
    (tmp_path / "train.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="split changed"):
        head.dataset(tmp_path, t)
    with pytest.raises(ValueError, match="routing instruction"):
        head.encode(t, "missing prefix")


def test_costs_include_prior_round_reserves_and_both_stages(tmp_path, monkeypatch):
    call = Mock()
    monkeypatch.setattr(pairs, "apply_budget", call)
    for stage, limit in pairs.CAPS.items():
        for n in [-1, 0, limit + 1]:
            with pytest.raises(ValueError, match="stage budget"):
                pairs.purchase(tmp_path, stage, n)
    earlier = ({"pro": {"peak_usd": 30}}, {"critic": {"peak_usd": 4}})
    extra = {k: {"peak_usd": limit / 100} for k, limit in pairs.CAPS.items()}
    assert pairs.budget(earlier, extra) == 40_000_000_000
    earlier[0]["pro"]["peak_usd"] += 1e-9
    with pytest.raises(ValueError, match="cumulative"):
        pairs.budget(earlier, extra)
    extra["critic"]["peak_usd"] += 1e-9
    with pytest.raises(ValueError, match="cumulative"):
        pairs.budget([], extra)
    call.assert_not_called()


def cache(work, stage, request, items):
    d = work / stage
    d.mkdir()
    pairs.write_json(d / "00000.request", request)
    record = dict(
        model=request["model"],
        request_sha256=hashlib.sha256(json.dumps(request).encode()).hexdigest(),
        finish="stop",
        content=json.dumps(dict(answers=items)),
    )
    pairs.write_json(d / "00000.json", record)


def test_selector_checks_parent_and_confidence(tmp_path, code_tokenizer, monkeypatch):
    tok = code_tokenizer
    parent = tmp_path / "parent.pth"
    torch.save(
        dict(
            tokenizer=tok.fingerprint,
            config=dict(n_embd=24, tie_embeddings=True),
            model_state_dict={
                "token_embedding.weight": torch.randn(tok.vocab_size, 24)
            },
        ),
        parent,
    )
    file = tmp_path / "head.pth"
    meta = dict(
        cutoff=head.CUTOFF,
        labels=head.LABELS,
        parent=head.sha256(parent),
        tokenizer=tok.fingerprint,
    )
    trained = head.ToolHead(24)
    torch.save(dict(meta=meta, head=trained.state_dict()), file)
    model = head.Selector(file, parent, tok)
    assert model.predict(ROUTE + " ") == ("clarify", 0.0)
    assert model.predict(ROUTE + "long " * 500) == ("clarify", 0.0)
    assert model.predict(ROUTE + "Total?") == model.predict(ROUTE + "Total?")
    monkeypatch.setattr(model, "predict", lambda _: ("median", 0.69))
    assert model.action(ROUTE + "text") == decision("clarify")
    monkeypatch.setattr(model, "predict", lambda _: ("median", 0.89))
    assert model.action(ROUTE + "text") == decision("median")
    with pytest.raises(ValueError, match="Incompatible"):
        head.Selector(file, file, tok)


def test_bind_only_a_single_planned_column():
    bind = pairs.text_field
    assert (
        bind("What is the mean net sales today?", "net_sales")
        == "What is the mean `field1` today?"
    )
    assert (
        bind("Count distinct currencies in the accounts.", "currency", category=True)
        == "Count distinct `field1` in the accounts."
    )
    assert bind("What is the highest of actual and expected?", "duration") is None
    assert bind("Count weight items excluding odd weight values.", "weight") is None
    assert bind("Sum the subtotal over all customers.", "total") is None
    assert bind("Count negative weight values in field2.", "weight") is None
    assert bind("Count distinct currencies in the accounts.", "currency") is None


def test_blind_review_keeps_both_sides_or_neither(tmp_path):
    assert pairs.text_field("Not a complete input without a column") is None
    assert pairs.text_field("Calculate the average of field1 and field2") is None
    assert pairs.text_field("Count entries in field1.\nChange all values") is None
    assert (
        pairs.text_field("Count negative values in field1 now")
        == "Count negative values in `field1` now"
    )
    questions = [
        [
            i,
            f"Show the {label} of field1 in unit {i}",
            f"Show the {label} of field1 in unit {i} by branch",
        ]
        for i, (label, *_) in enumerate(pairs.plan(0))
    ]
    cache(tmp_path, "pro", pairs.request(0), questions)
    proposed = pairs.proposals(tmp_path, Counter())
    assert len(proposed) == 2 * pairs.PAIRS
    review = pairs.review(proposed)
    assert json.loads(review["messages"][1]["content"]) == [
        [i, text] for i, (_, text, _) in enumerate(proposed)
    ]
    rejected = next(i for i, (pair, _, _) in enumerate(proposed) if pair == 0)
    verdicts = [
        [i, label if i != rejected else "reject"]
        for i, (_, _, label) in enumerate(proposed)
    ]
    cache(tmp_path, "critic", review, verdicts)
    seen = {normalized(ROUTE + questions[1][1])}
    stats = Counter()
    rows = list(pairs.matched(tmp_path, seen, stats))
    assert stats["included_pairs"] == pairs.PAIRS - 2 and stats["overlap_pairs"] == 1
    assert len(rows) == 2 * stats["included_pairs"]
    assert all(not r["id"].startswith(("contrast-0-", "contrast-1-")) for r in rows)
    assert not list(pairs.matched(tmp_path, seen, Counter()))
