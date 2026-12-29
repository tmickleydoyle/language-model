"""New wording must not grant a teacher control over Python targets."""

import json

import pytest

from scripts import prepare_contrasts as prep
from scripts.generate_local_teacher import CONTRAST_OPS, CONTRAST_TOPICS, contrasts


def test_teacher_payload_and_review_are_pinned(tmp_path):
    assert len(CONTRAST_TOPICS) == len(set(CONTRAST_OPS)) == 29
    for idx in range(29):
        job = contrasts(idx)
        assert job["model"] == prep.MODEL
        assert job["format"]["properties"]["queries"]["maxItems"] == 8
    req = tmp_path / "000.request.json"
    req.write_text(json.dumps(contrasts(0)))
    path = tmp_path / "000.json"
    good = ["List the length of each item.", "Count characters per entry."]
    queries = good + ["unreviewed"] * 5 + ["print(123)"]
    path.write_text(
        json.dumps(
            dict(
                index=0,
                model=prep.MODEL,
                digest=prep.DIGEST,
                request_sha256=prep.sha256(req),
                done_reason="stop",
                response=json.dumps(dict(queries=queries)),
            )
        )
    )
    batch = dict(index=0, sha256=prep.sha256(path), slots=[0, 1])
    assert prep.reviewed(tmp_path, [batch])[3000] == sorted(good)
    with pytest.raises(ValueError, match="sentence"):
        prep.reviewed(tmp_path, [dict(batch, slots=[0, 1, 7])])
    with pytest.raises(ValueError, match="index"):
        prep.reviewed(tmp_path, [dict(batch, slots=[0, -1])])
    with pytest.raises(ValueError, match="Unreviewed"):
        prep.reviewed(tmp_path, [dict(batch, sha256="changed")])
    req.write_text("{}")
    with pytest.raises(ValueError, match="Unexpected"):
        prep.reviewed(tmp_path, [batch])


@pytest.mark.parametrize("mode", ["prompt", "prefix", "infill"])
def test_teacher_only_changes_natural_language(mode):
    phrase = "Define `transform(values)` for a list of strings."
    req = {"mode": mode}
    if mode == "prompt":
        req["prompt"] = phrase
    else:
        req["prefix"] = "# " + phrase + "\ndef transform(values):\n    "
        if mode == "infill":
            req["suffix"] = "\n"
    row = dict(
        skill="function",
        operation=3001,
        phrase=phrase,
        request=req,
        answer="return [v.upper() for v in values]",
    )
    changed = prep.rephrase(row, "Capitalize each string fully.", 1)
    assert changed["answer"] == row["answer"]
    assert "Capitalize each string fully." in changed["phrase"]
    assert "`transform(values)`" in changed["phrase"]
    assert all(
        changed["request"][k].replace(changed["phrase"], phrase) == v
        for k, v in req.items()
    )
