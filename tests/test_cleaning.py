"""Counterfactual training pairs and the local teacher boundary."""

import json
import random

import pytest

from scripts import generate_local_teacher as teacher
from scripts import grounding, train_practice
from scripts import prepare_cleaning as prep


def test_filter_is_a_supervised_decision_not_a_prompt_substitution():
    terms = {prep.POLICY: ["Skip nulls."], 0: ["Give the sum of FIELD."]}
    grid = list(
        prep.grid(
            "policy",
            0,
            (0, 100),
            ("incoming_qty", "receipts"),
            None,
            False,
            terms,
            False,
            random.Random(7),
        )
    )
    for i in (0, 2):
        (plain, _), (clean, _) = grid[i : i + 2]
        prompt = clean["request"]["prompt"]
        assert (
            prompt.replace("Skip nulls. ", "").replace(" Skip nulls.", "")
            == plain["request"]["prompt"]
        )
        assert "is not None" not in plain["answer"]
        assert f"if r['{plain['name']}'] is not None" in clean["answer"]
        assert (
            plain["answer"].split("result = ")[1]
            == clean["answer"].split("result = ")[1]
        )


def test_review_rejects_unapproved_and_wrong_fields(tmp_path):
    req = tmp_path / "000.request.json"
    req.write_text(json.dumps(teacher.cleaning(0)))
    dest = tmp_path / "000.json"
    dest.write_text(
        json.dumps(
            dict(
                model=teacher.MODEL,
                digest=teacher.DIGEST,
                index=0,
                topic=teacher.CLEAN_TOPICS[0],
                done_reason="stop",
                request_sha256=prep.sha256(req),
                response=json.dumps(
                    dict(queries=["Find the sum of FIRST and SECOND."])
                ),
            )
        )
    )
    approvals = [dict(index=0, sha256=prep.sha256(dest), slots=[0])]

    def read():
        return prep.review_batches(
            tmp_path, approvals, (teacher.MODEL, teacher.DIGEST), "train"
        )

    with pytest.raises(ValueError, match="Unexpected wording"):
        read()
    req.write_text("{}")
    with pytest.raises(ValueError, match="Changed cleaning"):
        read()
    dest.write_text("{}")
    with pytest.raises(ValueError, match="Unreviewed"):
        read()


def test_each_axis_has_disjoint_training_and_validation_pairs(
    tmp_path, code_tokenizer, monkeypatch
):
    pools = {
        "functions": [f"fn_x{i:03}" for i in range(20)],
        "fields": [f"data_x{i:03}" for i in range(160)],
    }
    terms = {
        op: [
            f"Perform request {op} with "
            + ("FIRST and SECOND." if op in prep.PAIR_IDS else "FIELD.")
        ]
        for op in prep.CLEAN_OPS
    }
    terms[prep.POLICY] = ["Exclude nulls."]
    monkeypatch.setattr(prep, "collect", lambda *_: (pools, ("test", "model"), {}))
    monkeypatch.setattr(prep, "review_batches", lambda *_: terms)
    review = tmp_path / "review.json"
    review.write_text(json.dumps(dict(reserved=[], batches=[])))
    out = tmp_path / "cleaning"
    result = prep.build(
        None, None, review, out, code_tokenizer, rounds=2, validation_rounds=1
    )
    assert result["splits"]["train"]["checks"] == 480
    samples = []
    rows, splits, _ = train_practice.read_data(
        out, code_tokenizer, 512, records=samples
    )
    assert (
        len(grounding.targets(samples, rows, splits, code_tokenizer, attention=True))
        == 180
    )
    assert {r["axis"] for r in samples} == set(prep.AXES)
