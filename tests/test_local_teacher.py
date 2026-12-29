"""Only fixed reference recipes are ever verified, never generated text."""

import json
from string import ascii_lowercase

import pytest

from scripts import grounding, prepare_grounding, prepare_local_teacher, train_practice
from scripts.download_python_data import sha256


def test_generate_pins_teacher_and_retains_incomplete_jobs(tmp_path, monkeypatch):
    import sys

    pytest.importorskip("fcntl")
    from scripts import generate_local_teacher as teacher

    cache = tmp_path / "cache"
    model = dict(name=teacher.MODEL, digest="other")
    jobs = []

    def local(name, payload=None):
        if name == "version":
            return dict(version="test")
        if name == "tags":
            return dict(models=[model])
        assert name == "generate"
        jobs.append(payload)
        return dict(
            model=teacher.MODEL,
            done=True,
            done_reason="length",
            eval_count=1,
            total_duration=1000000,
            response="{",
            thinking="excluded",
        )

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(teacher, "request", local)
    monkeypatch.setattr(teacher, "check", lambda *args, **kwargs: (24, 0))
    monkeypatch.setattr(teacher, "memory", lambda: (24, 0))
    with pytest.raises(RuntimeError, match="Pinned"):
        teacher.generate(cache, "operations", end=1)
    assert not cache.exists()
    model["digest"] = teacher.DIGEST
    with pytest.raises(RuntimeError, match="Incomplete response"):
        teacher.generate(cache, "operations", end=1)
    record = json.loads((cache / "000.json").read_text())
    assert "thinking" not in record and record["request_sha256"] == sha256(
        cache / "000.request.json"
    )
    (cache / "001.request.json").write_text("{}")
    with pytest.raises(FileExistsError):
        teacher.generate(cache, "operations", first=1, end=2)
    assert jobs == [teacher.operations(0)]
    assert teacher.vocabulary(0)["keep_alive"] == jobs[0]["keep_alive"] == "75s"


@pytest.fixture
def cache(tmp_path):
    root = tmp_path / "teacher"
    root.mkdir()
    request = root / "000.request.json"
    request.write_text(json.dumps(dict(model="test")))
    data = dict(
        fields=[f"line{a}_sales{b}" for a in ascii_lowercase for b in "ab"]
        + [
            "price');raise Exception()#",
            "real\nname",
            "a.b",
            "abc__def",
            "blocked_charges",
        ],
        functions=[f"review{a}_values" for a in ascii_lowercase],
        questions=[
            "For our store, calculate the METRIC of FIELD.",
            "How many staff contributed to the METRIC of FIELD?",
            "Print the METRIC for FIELD if active.",
        ],
        requests=[
            "Implement SIGNATURE to return the METRIC.",
            "Write SIGNATURE to yield the METRIC.",
        ],
    )
    record = dict(
        model="test",
        index=0,
        digest="test-model-digest",
        response=json.dumps(data),
        done_reason="stop",
        request_sha256=sha256(request),
    )
    (root / "000.json").write_text(json.dumps(record))
    return root


def test_exact_filters_and_pinned_inputs(cache):
    pools, teacher, _ = prepare_local_teacher.collect(cache, {"blocked_charges"})
    assert teacher == ("test", "test-model-digest")
    assert len(pools["fields"]) == 52
    assert len(pools["questions"]) == len(pools["requests"]) == 1
    (cache / "000.request.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        prepare_local_teacher.collect(cache, set())


def test_verified_reproducible_examples(cache, tmp_path, code_tokenizer, monkeypatch):
    checked = []
    verify = prepare_local_teacher.verify

    def check(sample, text):
        assert "_sales" not in sample.code and "review" not in sample.code
        assert "blocked_charges" not in text
        checked.append(sample.code)
        verify(sample, text)

    for mod in (prepare_grounding, prepare_local_teacher):
        monkeypatch.setattr(mod, "verify", check)
    paths = [tmp_path / "one", tmp_path / "two"]
    for output in paths:
        meta = prepare_local_teacher.build(
            cache, output, code_tokenizer, {"blocked_charges"}, 1, 1
        )
        assert meta["splits"]["train"]["examples"] == 40
        records = []
        rows, splits, _ = train_practice.read_data(
            output, code_tokenizer, 512, records=records
        )
        focus = grounding.targets(records, rows, splits, code_tokenizer, attention=True)
        assert len(focus) == 80 and all(t.links for t in focus.values())
        assert {r["skill"] for r in records} == {
            "basic",
            "workflow",
            "function",
            "pair",
        }
        assert "blocked_charges" not in json.dumps(records)
    assert len(checked) == 2 * 80 * 4
    for name in ["source.json", "train.jsonl", "validation.jsonl"]:
        assert (paths[0] / name).read_bytes() == (paths[1] / name).read_bytes()
