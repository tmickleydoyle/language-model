"""Opt-in, label-free decoding tests for the trained copy head."""

from types import SimpleNamespace

import pytest
import torch

from language_model.config import Config
from language_model.model.gpt import IGNORE_INDEX, GPTLanguageModel
from scripts import complete_python, grounding, prepare_grounding, span_copy
from scripts import train_practice as fit


def test_only_token_exact_prompt_spans_can_be_targets():
    ids = torch.tensor([0, 6, 7, 8, 9, 6, 7, 9, 6, 7, 8])
    labels = torch.tensor([IGNORE_INDEX] * 4 + [6, 7, 9, 6, 7, 8, 2])
    target = grounding.Target(
        "g", (0, 1, 3, 4, 5), 2, ((4, 1), (5, 2), (7, 1), (8, 2), (9, 3))
    )
    assert span_copy.actions(ids, labels, target) == ((0, 1, 2), (3, 1, 3))
    labels[4] = 1
    assert span_copy.actions(ids, labels, target) == ((3, 1, 3),)
    bad = grounding.Target("g", (3,), 2, ((7, 5),))
    with pytest.raises(ValueError, match="outside"):
        span_copy.actions(ids, labels, bad)


def test_quoted_name_copies_after_a_generated_space(code_tokenizer):
    tok = code_tokenizer
    answer = "def get_total(values):\n    return sum(values)\n"
    row = dict(
        request=dict(mode="prompt", prompt="Write `get_total(values)` in Python."),
        answer=answer,
        answer_cuts=[4],
    )
    ids, labels = fit.encode(row, tok, 512)
    start = int((labels == IGNORE_INDEX).sum())
    assert tok.decode(labels[start:-1].tolist()) == answer
    spans = list(grounding.copy_spans(tok, answer, {"get_total", "values"}, cuts=[4]))
    links = grounding.copy_links(tok, ids[: start + 1].tolist(), spans)
    target = grounding.Target("g", tuple(t[0] for t in spans), 1, links)
    actions = span_copy.actions(ids, labels, target)
    assert [tok.decode(ids[a : b + 1].tolist()) for _, a, b in actions] == [
        "get_total",
        "values",
        "values",
    ]
    assert tok.decode(labels[start : start + actions[0][0]].tolist()) == "def "
    for cuts in ([0], [4, 4], [5], [len(answer)], [-1], [True]):
        with pytest.raises(ValueError, match="token boundary"):
            fit.encode(dict(row, answer_cuts=cuts), tok, 512)


def test_boundary_scores_ignore_answers_and_padding():
    head = span_copy.SpanCopy(8, 4)
    hidden = torch.randn(2, 8, 8, requires_grad=True)
    embeddings = torch.randn(2, 8, 8)
    lengths = torch.tensor([3, 5])
    kv, valid = head.keys(hidden, embeddings, lengths)
    states = hidden[[0, 1], [3, 6]]
    batch = torch.arange(2)
    scores = head(states, kv, valid, batch)
    assert scores.shape == (2, 2, 8)
    assert scores[0, :, 3:].isneginf().all() and scores[1, :, 5:].isneginf().all()
    changed = torch.where(valid.unsqueeze(-1), embeddings, -embeddings * 200)
    other = torch.where(valid.unsqueeze(-1), hidden, -hidden * 200)
    new, _ = head.keys(other, changed, lengths)
    torch.testing.assert_close(head(states, new, valid, batch), scores)
    mask = torch.arange(8) >= (lengths - 1)[:, None]
    loss = span_copy.loss(head, hidden, embeddings, mask, [((1, 1, 2),), ((0, 2, 4),)])
    loss.backward()
    assert all(p.grad.abs().sum() > 0 for p in head.parameters())
    assert torch.isfinite(hidden.grad).all()
    # An end before the predicted start is never an option.
    start, end = span_copy.boundaries(torch.tensor([[[0.0, 1, 0], [10, 0, 2]]]))
    assert start.item() == 1 and end.item() == 2


def tiny(tok):
    return GPTLanguageModel(
        Config(
            vocab_size=tok.vocab_size,
            n_layer=3,
            n_embd=16,
            n_head=2,
            n_kv_head=1,
            ffn_dim=32,
            block_size=512,
            dropout=0.0,
            device="cpu",
        )
    )


def test_ragged_copy_is_request_local_and_capped(code_tokenizer, monkeypatch):
    model = tiny(code_tokenizer).eval()
    model.span_copy = head = span_copy.SpanCopy(16)
    with torch.no_grad():
        head.gate.weight.zero_()
        head.gate.bias.fill_(8)

    def all_input(states, keys, valid, batch):
        positions = torch.arange(keys.shape[1]).float()
        scores = torch.stack([-positions, positions])
        return scores.masked_fill(~valid[batch, None], -torch.inf)

    monkeypatch.setattr(head, "forward", all_input)
    examples = ["price", "number_of_units", "portfolio_liquidation"]
    inputs = [
        (code_tokenizer.encode_literal(s), code_tokenizer.EOS_TOKEN_ID, cap)
        for s, cap in zip(examples, [1, 8, 15], strict=True)
    ]
    replies = complete_python.probe_batch(model, code_tokenizer, inputs)
    for args, row in zip(inputs, replies, strict=True):
        ids, _, cap = args
        assert row == {
            "code": code_tokenizer.decode((ids * cap)[:cap]),
            "finish": "length",
        }
        assert complete_python.probe_batch(model, code_tokenizer, [args]) == [row]
    request = dict(mode="prefix", prefix=examples[1], max_new_tokens=2)
    assert (
        complete_python.complete(model, code_tokenizer, request, require_stop=True)
        == ""
    )
    assert complete_python.complete(model, code_tokenizer, request)


def test_train_save_reload_and_parent_guards(
    tmp_path, code_tokenizer, code_tokenizer_dir, monkeypatch
):
    monkeypatch.setattr(fit.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(
        fit.shutil, "disk_usage", lambda p: SimpleNamespace(free=50 * fit.GIB)
    )
    monkeypatch.setattr(
        fit,
        "vm_bytes",
        lambda: {"Pages free": 20 * fit.GIB, "File-backed pages": 0, "Swapouts": 0},
    )
    model = tiny(code_tokenizer)
    parent = tmp_path / "parent.pth"
    fit.save_checkpoint(
        parent,
        dict(
            model_state_dict=model.state_dict(),
            config=model.config.to_dict(),
            tokenizer=code_tokenizer.fingerprint,
            step=1,
        ),
    )
    digest = fit.sha256(parent)
    args = SimpleNamespace(
        parent=parent,
        tokenizer=code_tokenizer_dir,
        data=tmp_path / "train",
        output=tmp_path / "fit",
        span_copy=True,
        tail_only=True,
        best_only=True,
        epochs=2,
        resume=False,
        grounding_mix=0.1,
    )
    prepare_grounding.build(args.data, code_tokenizer, 2, 1)
    fit.run(args)
    assert fit.sha256(parent) == digest
    assert not (args.output / "latest_tail.pth").exists()
    tail = fit.load_checkpoint(args.output / "best_tail.pth")
    assert tail["meta"]["span_copy"] == 1
    attach = complete_python.adapter_layers
    with pytest.raises(ValueError, match="literal"):
        attach(model, tail, digest, code_tokenizer)
    with pytest.raises(ValueError, match="parent"):
        attach(model, tail, "wrong", code_tokenizer, load_spans=True)
    layers = attach(model, tail, digest, code_tokenizer, load_spans=True)
    layers.load_state_dict(tail["tail"], assign=True)
    assert not model.span_copy.training
    assert torch.equal(model.span_copy.gate.weight, tail["tail"]["3.gate.weight"])
    args.init_adapter = args.output / "best_tail.pth"
    init_digest = fit.sha256(args.init_adapter)
    args.output = tmp_path / "continue"
    original_fit = fit.fit

    def check_init(student, *args, **kwargs):
        head = student.span_copy
        assert head.training and all(p.requires_grad for p in head.parameters())
        for name, value in head.state_dict().items():
            assert torch.equal(value, tail["tail"]["3." + name])
        return original_fit(student, *args, **kwargs)

    monkeypatch.setattr(fit, "fit", check_init)
    fit.run(args)
    continued = fit.load_checkpoint(args.output / "best_tail.pth")
    assert (
        continued["meta"]["init_adapter"]
        == init_digest
        == fit.sha256(args.init_adapter)
    )
    assert not torch.equal(
        continued["tail"]["3.gate.weight"], tail["tail"]["3.gate.weight"]
    )
    assert continued["meta"]["trainable"] == tail["meta"]["trainable"]
    args.output = tmp_path / "invalid"
    args.resume = True
    with pytest.raises(ValueError, match="cannot resume"):
        fit.run(args)
    args.resume = False
    args.grounding_mix = None
    with pytest.raises(ValueError, match="Span copy"):
        fit.run(args)
    assert not args.output.exists()
