"""The pilot compares solution bodies, not prompts, parent weights or padding."""

import hashlib
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.nn import functional as F

from language_model.config import Config
from language_model.data.token_dataset import TokenFileWriter, write_meta
from language_model.model.gpt import IGNORE_INDEX, GPTLanguageModel
from language_model.training.lm_trainer import load_checkpoint, save_checkpoint
from scripts import distill_analyst as data
from scripts import train_distillation as pilot
from scripts.prepare_business import parse_query, script


def pair():
    q = parse_query("SELECT SUM(cost) FROM orders WHERE status = 'paid'")
    prompt, code = script(q)
    imports, control = code.split(data.START)
    return dict(
        id=77,
        prompt=prompt,
        header=imports + data.START,
        control=control.removesuffix(data.END),
        teacher="items = [x['cost'] for x in rows if x['status'] == 'paid']\nresult = sum(items) if items else None\n",
    ), {77: q}


def setup_teacher(root, monkeypatch):
    monkeypatch.setattr(data, "LIMIT", 1)
    row, _ = pair()
    teacher = row.pop("teacher")
    data.write_json(root / "selection.json", dict(rows=[row]))
    monkeypatch.setenv("DEEPSEEK_API_TOKEN", "test-credential")
    message = dict(
        content=json.dumps(dict(solutions=[dict(id=row["id"], body=teacher)]))
    )
    fake = json.dumps(
        dict(
            model=data.MODEL,
            usage=dict(prompt_tokens=10, completion_tokens=8),
            choices=[dict(finish_reason="stop", message=message)],
        )
    ).encode()
    post = Mock(return_value=io.BytesIO(fake))
    monkeypatch.setattr(data.urllib.request, "urlopen", post)
    return row, post


def test_teacher_never_sees_answers_or_rebills_a_cached_request(tmp_path, monkeypatch):
    row, post = setup_teacher(tmp_path, monkeypatch)
    data.generate(tmp_path)
    data.generate(tmp_path)
    assert post.call_count == 1
    submitted = json.loads(post.call_args.args[0].data)
    assert json.loads(submitted["messages"][-1]["content"]) == [
        {k: row[k] for k in ("id", "prompt", "header")}
    ]
    assert submitted["max_tokens"] == data.OUTPUT_TOKENS
    assert data.answers(tmp_path, [row]) == {77: pair()[0]["teacher"]}
    for path in (tmp_path / "teacher").iterdir():
        assert "test-credential" not in path.read_text()
    row["prompt"] = "a different task"
    with pytest.raises(ValueError, match="stale"):
        data.answers(tmp_path, [row])


def test_timeout_is_not_retried_automatically(tmp_path, monkeypatch):
    _, post = setup_teacher(tmp_path, monkeypatch)
    post.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        data.generate(tmp_path)
    with pytest.raises(FileExistsError):
        data.generate(tmp_path)
    assert post.call_count == 1


def test_verification_requires_both_scripts_on_every_sqlite_fixture():
    row, source = pair()
    teacher = {77: row.pop("teacher")}
    review = list(data.review_batch([row], teacher, source, []))
    results = [c["expected"] for c in data.cases(source[77])]
    assert results[:4] == [None, -5, 11.5, None]
    observations = {
        hashlib.sha256(code.encode()).hexdigest(): results.copy()
        for code in review[0]["programs"].values()
    }

    def verify():
        return list(data.verified_pairs([row], teacher, source, review, observations))

    assert verify() == [dict(row, teacher=teacher[77], cases=8)]
    for outputs in observations.values():
        outputs[-1] = "wrong"
        assert not verify()
        outputs[-1] = results[-1]
    observations.popitem()
    assert not verify()
    held = dict(
        prefix=row["header"],
        middle=row["control"],
        suffix=data.END,
        prompt="another prompt",
    )
    with pytest.raises(ValueError, match="template"):
        list(data.review_batch([row], teacher, source, [held]))
    with pytest.raises(ValueError, match="instruction"):
        list(
            data.review_batch(
                [row], teacher, source, [dict(held, prompt=row["prompt"].upper())]
            )
        )


def test_shared_context_and_loss_masks(code_tokenizer):
    row, _ = pair()
    tok = code_tokenizer
    control = pilot.paired_batch(tok, [row], "control", 1024)
    teacher = pilot.paired_batch(tok, [row], "teacher", 1024)
    assert control[0].shape == teacher[0].shape
    for i in range(3):
        prompts = []
        for (x, y), arm in zip([control, teacher], pilot.ARMS, strict=True):
            mask = y[i] != IGNORE_INDEX
            start = int(mask.long().argmax())
            answers = y[i, mask].tolist()
            assert answers[-1] == tok.EOS_TOKEN_ID
            assert x[i, start + 1 : start + len(answers)].tolist() == answers[:-1]
            prompts.append(x[i, : start + 1].tolist())
            if i == 0:
                assert answers[-2] == tok.special_id("<|im_end|>")
                assert tok.decode(answers[:-2]) == row["header"] + row[arm] + data.END
            elif i == 1:
                assert tok.decode(answers[:-1]) == row[arm] + data.END
            else:
                assert prompts[-1][-1] == tok.special_id("<|fim_middle|>")
                assert tok.decode(answers[:-1]) == row[arm]
        assert prompts[0] == prompts[1]
    with pytest.raises(ValueError, match="context"):
        pilot.paired_batch(tok, [row], "control", 30)


def test_serial_arms_keep_the_teacher_cache_and_parent_intact(
    tmp_path, monkeypatch, code_tokenizer_dir, code_tokenizer
):
    tok = code_tokenizer
    cfg = Config(
        vocab_size=tok.vocab_size,
        n_embd=16,
        n_head=2,
        n_kv_head=1,
        n_layer=2,
        ffn_dim=32,
        block_size=512,
        dropout=0.0,
        device="cpu",
    )
    parent = tmp_path / "parent.pth"
    save_checkpoint(
        parent,
        dict(
            step=192,
            config=cfg.to_dict(),
            model_state_dict=GPTLanguageModel(cfg).state_dict(),
            tokenizer=tok.fingerprint,
        ),
    )
    monkeypatch.setattr(
        pilot,
        "vm_bytes",
        lambda: {"Pages free": 20 * pilot.GIB, "File-backed pages": 0, "Swapouts": 0},
    )
    monkeypatch.setattr(pilot.torch, "set_num_threads", lambda n: None)
    row, post = setup_teacher(tmp_path, monkeypatch)
    data.generate(tmp_path)
    replies = tmp_path / "teacher/00.json"
    original = data.sha256(replies)
    data.write_json(
        tmp_path / "pairs.json", [dict(row, teacher=pair()[0]["teacher"], cases=8)]
    )
    (tmp_path / "near").mkdir()
    questions = tmp_path / "near/questions.json"
    data.write_json(
        questions,
        [
            dict(
                name="holdout",
                request=dict(mode="prefix", prefix="foo = ", max_new_tokens=2),
            )
        ],
    )
    data.write_json(
        tmp_path / "plan.json",
        dict(
            parent_sha256=data.sha256(parent),
            selection=data.sha256(tmp_path / "selection.json"),
            pairs=data.sha256(tmp_path / "pairs.json"),
            quiz_hashes={
                name: data.sha256(questions)
                for name in ["deepseek", "business", "near"]
            },
        ),
    )
    with TokenFileWriter(tmp_path / "val.bin", tok.vocab_size) as f:
        f.write([3, 7, 12] * 200)
    write_meta(tmp_path, tok.vocab_size, {"val": 600}, tok.fingerprint)
    order = []
    for arm, folder in [("control", "control"), ("teacher", "distilled")]:
        args = SimpleNamespace(
            work=tmp_path,
            parent=parent,
            arm=arm,
            questions=questions,
            challenge=questions,
            validation=tmp_path,
            tokenizer=code_tokenizer_dir,
        )
        pilot.run(args)
        output = tmp_path / folder
        order.append(
            [
                e["order_sha256"]
                for e in json.loads((output / "metrics.json").read_text())["epochs"]
            ]
        )
        state = load_checkpoint(output / "tail-4.pth")
        assert state["meta"]["parent"] == data.sha256(parent)
        assert state["meta"]["arm"] == arm and set(state) == {
            "block",
            "norm",
            "step",
            "meta",
        }
        assert (output / "business/answers-4.json").exists()
        with pytest.raises(FileExistsError):
            pilot.run(args)
    assert data.sha256(replies) == original and post.call_count == 1
    assert order[0] == order[1] and len(order[0]) == 4


def test_cached_features_match_full_forward_and_parent_is_immutable(
    tmp_path, code_tokenizer
):
    tok = code_tokenizer
    cfg = Config(
        vocab_size=tok.vocab_size,
        n_embd=16,
        n_head=2,
        n_kv_head=1,
        n_layer=2,
        ffn_dim=32,
        block_size=32,
        dropout=0.0,
        device="cpu",
    )
    source = GPTLanguageModel(cfg).eval()
    parent = tmp_path / "parent.pth"
    save_checkpoint(
        parent,
        dict(
            step=7,
            config=cfg.to_dict(),
            model_state_dict=source.state_dict(),
            tokenizer=tok.fingerprint,
        ),
    )
    before = data.sha256(parent)
    model, step = pilot.load_parent(parent, tok)
    assert step == 7 and model.lm_head.weight is model.token_embedding.weight
    assert all(
        p.requires_grad == name.startswith(("blocks.1.", "norm."))
        for name, p in model.named_parameters()
    )
    ids = torch.randint(0, tok.vocab_size, (3, 16))
    labels = ids.roll(-1, 1)
    labels[0, 3:] = IGNORE_INDEX
    labels[1, :6] = IGNORE_INDEX
    cached = pilot.features(model, ids)
    assert not cached.requires_grad
    predictions, _ = source(ids)
    expected = torch.stack(
        [F.cross_entropy(predictions[i], labels[i]) for i in range(len(ids))]
    ).mean()
    actual = pilot.response_loss(model, cached, labels)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    torch.optim.AdamW(p for p in model.parameters() if p.requires_grad).step()
    assert not torch.equal(model.norm.weight, source.norm.weight)
    assert data.sha256(parent) == before
    assert torch.equal(
        load_checkpoint(parent)["model_state_dict"]["norm.weight"], source.norm.weight
    )
    assert torch.equal(pilot.features(model, ids), cached)
    torch.testing.assert_close(
        pilot.response_loss(model, cached, labels),
        torch.stack(
            [model(ids[i : i + 1], labels[i : i + 1])[1] for i in range(len(ids))]
        ).mean(),
    )
