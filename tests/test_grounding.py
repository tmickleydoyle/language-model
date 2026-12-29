"""Contrast supervision uses only locally verified recipes, never model execution."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from language_model.config import Config
from language_model.model.gpt import IGNORE_INDEX, GPTLanguageModel
from scripts import grounding
from scripts import prepare_grounding as data
from scripts import train_practice as fit


@pytest.fixture
def grids(tmp_path, code_tokenizer):
    path = tmp_path / "data"
    data.build(path, code_tokenizer, 2, 1)
    records = []
    rows, splits, _ = fit.read_data(path, code_tokenizer, 512, records=records)
    return records, rows, splits


def test_reproducible_grids_and_holdouts(grids, tmp_path, code_tokenizer):
    records, rows, splits = grids
    replica = tmp_path / "replica"
    report = data.build(replica, code_tokenizer, 2, 1)
    for name in ("train.jsonl", "validation.jsonl", "source.json"):
        assert (replica / name).read_bytes() == (tmp_path / "data" / name).read_bytes()
    assert report["splits"]["train"]["checks"] == 72 * len(data.INPUTS)
    grounding.check_holdout(records, splits)
    focus = grounding.targets(records, rows, splits, code_tokenizer)
    names, pairs, phrases = set(), set(), set()
    for split, indices in splits.items():
        part = [records[i] for i in indices]
        counts = Counter((r["skill"], r["request"]["mode"]) for r in part)
        assert len(counts) == 9
        assert set(counts.values()) == {8}
        for start in range(indices.start, indices.stop, 4):
            grid = records[start : start + 4]
            pair = frozenset(r["operation"] for r in grid)
            assert len(pair) == 2
            if split == "train":
                pairs.add(pair)
            else:
                assert pair not in pairs
            current = {r[k] for r in grid for k in ("name", "fixed")} - {None}
            assert not names & current
            names.update(current)
        for i in indices:
            item = records[i]
            if split == "train":
                phrases.add(item["phrase"])
            else:
                assert item["phrase"] not in phrases
            a, b = rows[i][1], rows[i ^ 1][1]
            a, b = a[a != IGNORE_INDEX], b[b != IGNORE_INDEX]
            pivot = focus[i].choice
            assert torch.equal(a[:pivot], b[:pivot]) and a[pivot] != b[pivot]
            assert max(focus[i].copies) < len(a) - 1
            assert code_tokenizer.decode(a[:-1].tolist()) == item["answer"]
    with pytest.raises(FileExistsError):
        data.build(replica, code_tokenizer, 2, 1)
    with pytest.raises(ValueError, match="pool"):
        data.build(replica, code_tokenizer, 500, 1)


def test_novel_holdout_has_no_training_components(grids):
    records, _, splits = grids
    assert len(set(data.HELD_DOMAINS)) == len(data.DOMAINS)
    assert len(set(data.HELD_MEASURES)) == len(data.MEASURES)
    assert not set(data.HELD_DOMAINS + data.HELD_MEASURES) & set(
        data.DOMAINS + data.MEASURES
    )
    start = splits["validation"].start
    records[start + 4]["phrase"] = "different"
    with pytest.raises(ValueError, match="Mismatched"):
        grounding.check_holdout(records, splits)
    records[0]["name"] = records[start + 4]["name"]
    with pytest.raises(ValueError, match="Training identifier word"):
        grounding.check_holdout(records, splits)


def test_refuse_malformed_contrasts(grids, code_tokenizer):
    records, rows, splits = grids
    with pytest.raises(ValueError, match="complete"):
        grounding.targets(records, rows, {"train": range(3)}, code_tokenizer)
    mixed = dict(splits, validation=range(4))
    with pytest.raises(ValueError, match="held-out"):
        grounding.targets(records, rows, mixed, code_tokenizer)
    records[0]["answer"] += "oops"
    with pytest.raises(ValueError, match="isolated"):
        grounding.targets(records, rows, splits, code_tokenizer)


def test_identifier_offsets_and_normalized_loss(grids, code_tokenizer):
    # A space joined to the identifier belongs to its first target; a suffix
    # of another identifier is not a reference. Count repeated copies too.
    text = "def the(daily_net):\n    return the(daily_net) + other_daily_net"
    tokens = code_tokenizer.encode_literal(text)
    pos = grounding.copy_positions(code_tokenizer, text, {"the", "daily_net"})
    copied = code_tokenizer.decode([tokens[i] for i in pos])
    assert copied.replace(" ", "") == "thedaily_netthedaily_net"
    records, rows, splits = grids
    focus = grounding.targets(records, rows, splits, code_tokenizer)
    weights = grounding.weights(rows, splits["train"], focus, 0.4)
    assert set(weights) == set(splits["train"])
    for i, w in weights.items():
        assert len(w) == (rows[i][1] != IGNORE_INDEX).sum()
        assert w.sum().item() == pytest.approx(1)
        assert w.min() > 0
        expected = torch.full_like(w, 0.6 / len(w))
        for j in focus[i].copies:
            expected[j] += 0.2 / len(focus[i].copies)
        expected[focus[i].choice] += 0.2
        torch.testing.assert_close(w, expected)


def test_copy_links_use_input_and_shifted_queries(grids, code_tokenizer):
    records, rows, splits = grids
    focus = grounding.targets(records, rows, splits, code_tokenizer, attention=True)
    for i, target in focus.items():
        ids, labels, _ = rows[i]
        prompt_size = int((labels == IGNORE_INDEX).sum()) + 1
        assert target.links
        for j, (query, key) in zip(target.copies, target.links, strict=True):
            assert query == prompt_size - 1 + j
            assert 0 <= key < prompt_size <= query + 1 < len(ids)
            assert labels[query] == ids[query + 1]
            src = code_tokenizer.decode([ids[key].item()]).strip()
            dst = code_tokenizer.decode([labels[query].item()]).strip()
            assert src and dst and src[0] == dst[0]
        row = records[i]
        if row["skill"] == "function" and row["request"]["mode"] != "prompt":
            # In both prefix and FIM the real signature supersedes the comment.
            first_key = target.links[0][1]
            assert "def " in code_tokenizer.decode(ids[:first_key].tolist())
        if row["skill"] == "workflow":
            keys = [src for _, src in target.links]
            assert keys[: len(keys) // 2] == keys[len(keys) // 2 :]


def test_copy_links_handle_leading_space_and_word_boundaries(code_tokenizer):
    tok = code_tokenizer
    prompt = tok.encode_literal("the_cat and other_the_cat")
    spans = list(grounding.copy_spans(tok, "def the_cat():", {"the_cat"}))
    links = grounding.copy_links(tok, prompt, spans)
    assert links[0][1] == 0
    assert max(key for _, key in links) < len(tok.encode_literal("the_cat"))
    with pytest.raises(ValueError, match="absent"):
        grounding.copy_links(tok, tok.encode_literal("other_the_cat"), spans)


@pytest.mark.parametrize("qk_norm", [True, False])
def test_copy_attention_matches_causal_gqa_and_backpropagates(qk_norm):
    config = Config(
        vocab_size=64,
        n_layer=2,
        n_embd=32,
        n_head=4,
        n_kv_head=2,
        ffn_dim=64,
        block_size=16,
        dropout=0.0,
        qk_norm=qk_norm,
        device="cpu",
    )
    model = GPTLanguageModel(config)
    layer = model.blocks[-1]
    attn = layer.attention
    x = torch.randn(2, 8, 32)
    targets = [
        grounding.Target("a", (0, 2), 1, ((3, 1), (5, 2))),
        grounding.Target("b", (0,), 1, ((2, 0),)),
    ]
    observe = grounding.CopyAttention(targets)
    expected = layer(x)[0]
    actual = layer(x, observe_qk=observe)[0]
    torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    with torch.no_grad():
        h = layer.attention_norm(x)
        q = attn.q_proj(h).view(2, 8, 4, 8).transpose(1, 2)
        k = attn.k_proj(h).view(2, 8, 2, 8).transpose(1, 2)
        if qk_norm:
            q, k = attn.q_norm(q), attn.k_norm(k)
        # An identity value matrix reads out the decoder's causal distribution.
        probs = torch.nn.functional.scaled_dot_product_attention(
            attn.rope(q),
            attn.rope(k).repeat_interleave(2, 1),
            torch.eye(8).expand(2, 4, 8, 8),
            is_causal=True,
        )
        first = probs[0, ::2, [3, 5], [1, 2]]
        second = probs[1, ::2, 2, 0]
        torch.testing.assert_close(
            observe.loss, -(first.log().mean() + second.log().mean()) / 2
        )
        torch.testing.assert_close(
            observe.mass, torch.stack([first.mean(), second.mean()])
        )
        changed = x.clone()
        changed[0, 6:] *= 200
        changed[1, 3:] *= 200
        again = grounding.CopyAttention(targets)
        layer(changed, observe_qk=again)
        torch.testing.assert_close(observe.loss, again.loss)
    assert not observe.mass.requires_grad
    observe.loss.backward()
    q_grad = attn.q_proj.weight.grad.view(4, 8, 32)
    assert q_grad[::2].abs().sum() > 0 and q_grad[1::2].count_nonzero() == 0
    assert attn.k_proj.weight.grad.abs().sum() > 0
    assert attn.v_proj.weight.grad is None
    with pytest.raises(ValueError, match="uncached"):
        layer(x, {}, observe_qk=observe)


def test_exact_grid_includes_stop_and_beats_lower_loss():
    targets = {i: grounding.Target("one", (0, 1), 2) for i in range(4)}
    hits = {i: [True] * 4 for i in targets}
    perfect = dict(grounding.measure(targets, hits), validation=0.8)
    hits[0][-1] = False
    missed_stop = dict(grounding.measure(targets, hits), validation=0.1)
    assert missed_stop["exact"] == 3 and missed_stop["grids_exact"] == 0
    assert missed_stop["copy_exact"] == missed_stop["operation_choice"] == 4
    assert fit.selection_key(perfect) < fit.selection_key(missed_stop)
    hits[1][1] = hits[2][2] = False
    weaker = dict(grounding.measure(targets, hits), validation=0.01)
    assert weaker["copy_exact"] == weaker["operation_choice"] == 3
    assert fit.selection_key(missed_stop) < fit.selection_key(weaker)
    assert fit.selection_key(dict(validation=1)) < fit.selection_key(dict(validation=2))


def test_transfer_beats_more_answers_on_familiar_parts_only():
    focus = {
        i: grounding.Target("validation-0" if i < 4 else "novel-0", (0,), 1)
        for i in range(8)
    }
    hits = {i: [i < 4, True, True] for i in focus}
    memorized = dict(grounding.measure(focus, hits), validation=0.05)
    assert memorized["novel"]["copy_exact"] == 0
    assert memorized["recombined"]["grids_exact"] == 1
    hits[0][0] = hits[1][0] = False
    hits[4][0] = True
    transfer = dict(grounding.measure(focus, hits), validation=0.2)
    assert transfer["exact"] < memorized["exact"]
    assert fit.selection_key(transfer) < fit.selection_key(memorized)


@pytest.mark.parametrize("attention_weight", [0.0, 0.25])
def test_matched_training_and_resume(
    grids, tmp_path, code_tokenizer, code_tokenizer_dir, monkeypatch, attention_weight
):
    monkeypatch.setattr(fit.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(
        fit.shutil, "disk_usage", lambda path: SimpleNamespace(free=40 * fit.GIB)
    )
    monkeypatch.setattr(
        fit,
        "vm_bytes",
        lambda: {"Pages free": 20 * fit.GIB, "File-backed pages": 0, "Swapouts": 0},
    )
    config = Config(
        vocab_size=code_tokenizer.vocab_size,
        n_embd=16,
        n_head=2,
        n_kv_head=1,
        n_layer=3,
        ffn_dim=32,
        block_size=512,
        dropout=0.0,
        device="cpu",
    )
    parent = tmp_path / "parent.pth"
    model = GPTLanguageModel(config)
    fit.save_checkpoint(
        parent,
        dict(
            config=config.to_dict(),
            step=4,
            tokenizer=code_tokenizer.fingerprint,
            model_state_dict=model.state_dict(),
        ),
    )
    before = fit.sha256(parent)
    args = SimpleNamespace(
        parent=parent,
        tokenizer=code_tokenizer_dir,
        data=tmp_path / "data",
        output=tmp_path / "control",
        tail_only=True,
        epochs=2,
        resume=False,
        grounding_mix=0.0,
    )
    fit.run(args)
    control = fit.load_checkpoint(args.output / "latest_tail.pth")
    # A zero mix uses unmodified CE and reports the same validation loss.
    args.output = tmp_path / "original"
    args.grounding_mix = None
    fit.run(args)
    original = fit.load_checkpoint(args.output / "latest_tail.pth")
    for k, v in control["tail"].items():
        assert torch.equal(v, original["tail"][k])
    assert "exact" not in original["history"][0]
    assert control["history"][0]["validation"] == original["history"][0]["validation"]
    args.output = tmp_path / "candidate"
    args.copy_attention_weight = attention_weight
    mix = 0.0 if attention_weight else 0.4
    args.grounding_mix = mix
    fit.run(args)
    last = fit.load_checkpoint(args.output / "latest_tail.pth")
    assert not torch.equal(control["tail"]["2.weight"], last["tail"]["2.weight"])
    best = min(last["history"], key=fit.selection_key)
    assert best["grids"] == 18 and best["validation_examples"] == 72
    assert best["novel"]["grids"] == best["recombined"]["grids"] == 9
    assert best["step"] == fit.load_checkpoint(args.output / "best_tail.pth")["step"]
    if attention_weight:
        assert last["meta"]["copy_attention_weight"] == attention_weight
        assert best["copy_attention_loss"] > 0
        assert 0 < best["novel"]["attention_mass"] < 1
        assert 0 < best["recombined"]["attention_mass"] < 1
    else:
        assert "copy_attention_weight" not in last["meta"]
        assert "attention_mass" not in best
    save = fit.save_checkpoint

    def interrupt(path, state):
        save(path, state)
        if path.name == "latest_tail.pth":
            raise InterruptedError

    args.output = tmp_path / "restart"
    monkeypatch.setattr(fit, "save_checkpoint", interrupt)
    with pytest.raises(InterruptedError):
        fit.run(args)
    monkeypatch.setattr(fit, "save_checkpoint", save)
    args.resume = True
    args.copy_attention_weight = 0.0
    args.grounding_mix = 0.0
    with pytest.raises(ValueError, match="inputs changed"):
        fit.run(args)
    args.grounding_mix = mix
    args.copy_attention_weight = attention_weight
    fit.run(args)
    resumed = fit.load_checkpoint(args.output / "latest_tail.pth")
    for k, v in last["tail"].items():
        assert torch.equal(resumed["tail"][k], v)
    assert fit.sha256(parent) == before
    args.resume = False
    args.output = tmp_path / "bad"
    for args.grounding_mix in (-1, 1, float("nan")):
        with pytest.raises(ValueError, match="Grounding"):
            fit.run(args)
    args.grounding_mix = None
    for args.copy_attention_weight in (-1, float("nan"), float("inf"), 0.25):
        with pytest.raises(ValueError, match="Copy attention"):
            fit.run(args)
    args.grounding_mix = 0.4
    args.branch_weight = 5
    with pytest.raises(ValueError, match="Grounding"):
        fit.run(args)
    assert not args.output.exists()
