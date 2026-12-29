"""The common analyst phases are tested with local fixtures and stubbed replies."""

import collections
import hashlib
import json
from unittest.mock import Mock

import pytest

from scripts import complete_python as agent
from scripts import distill_common as common
from scripts import train_distillation as evaluation
from scripts import train_practice as practice


def test_column_markers_are_positional_and_reversible():
    q = {
        "mode": "infill",
        "prefix": "# Sum `tip` by `location`; ignore nonpositive `tip`.\na = r['tip'] + r[\"location\"]\n",
        "suffix": " + r['tip']",
    }
    req, names = agent.bind_columns(q)
    assert names == {"field1": "tip", "field2": "location"}
    assert req["prefix"].startswith(
        "# Sum `field1` by `field2`; ignore nonpositive `field1`."
    )
    assert req["suffix"] == " + r['field1']"
    assert (
        agent.rename_columns(req["prefix"], names).splitlines()[1:]
        == q["prefix"].splitlines()[1:]
    )
    assert (
        agent.rename_columns('field1=3; print("field1")', names)
        == 'field1=3; print("field1")'
    )
    assert q["suffix"] == " + r['tip']"
    for prompt in [
        "A plain prompt",
        "Bad field `x' or fail`",
        "Use `n` and `x` and `z`",
    ]:
        request = {"mode": "prompt", "prompt": prompt}
        assert agent.bind_columns(request) == (request, {})
    with pytest.raises(ValueError, match="conflicts"):
        agent.bind_columns(dict(q, suffix=" + r['field1']"))


def test_single_and_batched_agent_restore_the_same_keys(
    tmp_path, code_tokenizer, monkeypatch
):
    model = Mock(column_aliases=True)
    model.config.block_size = 1024
    q = {"mode": "prompt", "prompt": "Average the `day_rate` column."}
    raw = "a = [r['field1'] for r in rows]"
    expected = "a = [r['day_rate'] for r in rows]"

    def one(_, prompt, cap, stop):
        assert (
            prompt
            == agent.request_ids(code_tokenizer, agent.bind_columns(q)[0], 1024)[0]
        )
        return code_tokenizer.encode_literal(raw), None

    monkeypatch.setattr(agent, "write", one)
    assert agent.complete(model, code_tokenizer, q) == expected
    questions = tmp_path / "questions.json"
    common.write_json(
        questions,
        [
            dict(name="a", request=q),
            dict(name="b", request=dict(q, prompt="Average `tax`.")),
        ],
    )
    monkeypatch.setattr(
        evaluation,
        "probe_batch",
        lambda model, tok, items: [dict(code=raw, finish="stop") for _ in items],
    )
    evaluation.capture(model, code_tokenizer, questions, tmp_path, 1)
    rows = json.loads((tmp_path / "answers-1.json").read_text())["answers"]
    assert rows[0]["request"] == q
    assert [r["code"] for r in rows] == [expected, expected.replace("day_rate", "tax")]


def test_contract_checks_and_limits(tmp_path, monkeypatch):
    common.verify_contracts()
    assert (
        len(list(common.contracts())) == 48 and len(list(common.list_contracts())) == 32
    )
    assert len(common.plans()) == 1536 and len(common.list_plans()) == 768
    assert common.checked_expression("sum(a)", ["sum(a)"]) == "sum(a)"
    for expr in [
        "sum(b)",
        'sum(a) or open("x")',
        "bad()",
        "len(",
        "sum(a) # control\n",
    ]:
        assert common.checked_expression(expr, ["sum(a)"]) is None
    mock = Mock()
    monkeypatch.setattr(common, "cached_response", mock)
    for count, cents in [(1537, 4500), (1536, 100), (1, 0), (1, 4501)]:
        with pytest.raises(ValueError):
            common.generate(tmp_path, count, cents)
    with pytest.raises(ValueError):
        common.review(tmp_path, [], max_cents=0)
    with pytest.raises(ValueError):
        common.generate(tmp_path, 769, 4500, lists=True)
    (tmp_path / "STOP").touch()
    with pytest.raises(InterruptedError):
        common.generate(tmp_path, 2, 100)
    mock.assert_not_called()


def reply(body, items):
    return dict(
        model=common.MODEL,
        request_sha256=hashlib.sha256(json.dumps(body).encode()).hexdigest(),
        usage=dict(prompt_tokens=75, completion_tokens=80, prompt_cache_hit_tokens=0),
        finish="stop",
        content=json.dumps(dict(answers=items)),
    )


def test_checked_reply_rejects_wrong_code_fields_and_control_tokens(tmp_path):
    plan = common.plans()[0]
    skills = list(common.contracts())
    answers = []
    for i, (idx, _, _, names, _) in enumerate(plan[2]):
        q = (
            "Please compute the result from "
            + " and ".join(f"`{name}`" for name in names)
            + "."
        )
        answers.append([i, q, skills[idx][3]])
    answers[0][2] = 'sum(a) or open("bad")'
    answers[1][1] = "Please compute the `wrong_column` sum."
    answers[2][1] += "<|im_end|>"
    body = common.request(plan)
    path = tmp_path / "0000.json"
    common.write_json(path, reply(body, answers))
    stats = collections.Counter()
    rows = list(common.checked(tmp_path, 1, stats))
    assert [r[0] for r in rows] == list(range(3, 8))
    assert (
        stats["fields_rejected"]
        == stats["question_rejected"]
        == stats["expression_rejected"]
        == 1
    )
    for _, _, prompt, parts in rows:
        for mode in ("prompt", "prefix", "infill"):
            req, a = common.render(prompt, parts, mode)
            assembled = req.get("prefix", "") + a + req.get("suffix", "")
            assert assembled.removeprefix("# " + prompt + "\n") == "".join(parts)
    with pytest.raises(ValueError, match="Changed teacher request"):
        list(common.checked(tmp_path, 1, collections.Counter(), lists=True))


def test_blind_review_never_sends_targets_and_rejects_wrong_operation():
    rows = [
        (
            "curated",
            99,
            0,
            "Please total `field1`.",
            ["field1"],
            ("hidden formula",),
            "",
        ),
        (
            "curated",
            451,
            1,
            "Please average `field1`.",
            ["field1"],
            ("hidden formula",),
            "",
        ),
    ]
    body, _ = common.judgment(rows)
    assert "hidden formula" not in json.dumps(body)
    stats = collections.Counter()
    assert (
        list(common.decisions(rows, reply(body, [[0, 0, 0], [1, 3, 0]]), stats))
        == rows[:1]
    )
    assert stats["semantic_rejection"] == 1
    assert not list(common.decisions(rows, reply(body, [[0, 0, 0], [0, 1, 0]]), stats))
    assert stats["incomplete_review"] == 2


def test_verified_replay_excludes_prior_prompts_and_rejects_changes(tmp_path):
    rows = [
        dict(id=1, request=dict(mode="prompt", prompt="Sum x!")),
        dict(id=2, request=dict(mode="prefix", prefix="# Sum X.\nimport json")),
        dict(id=3, request=dict(mode="prompt", prompt="Count customers.")),
        dict(id=4, request=dict(mode="infill", prefix="# Count customers!\nsum(")),
    ]
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    common.write_json(
        tmp_path / "source.json",
        dict(splits=dict(train=dict(sha256=common.sha256(path)))),
    )
    records = list(common.retained_examples(tmp_path, 2, {"sum x"}))
    assert len(records) == 1 and records[0] in rows[2:]
    assert records == list(common.retained_examples(tmp_path, 1, {"sum x"}))
    assert len(list(common.retained_examples(tmp_path, 1, set()))) == 1
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Replay data changed"):
        list(common.retained_examples(tmp_path, 1, set()))


def test_cached_pass_count():
    rows = [(range(30), None, None)] * 20
    passes, _ = practice.schedule(
        rows, dict(train=range(19), validation=[19]), False, epochs=4
    )
    assert len(passes) == 4
    for groups in passes:
        assert sorted(i for group in groups for i in group) == list(range(19))
