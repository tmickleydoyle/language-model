"""Selection prioritizes fewer unsafe actions on held-out routing requests."""

import json

import pytest
import torch

from scripts import prepare_action_contrasts as pairs
from scripts import train_tool_head as train
from scripts.prepare_tool_calls import decision, route_input


def test_precision_selection_counts_only_confident_aggregate_proposals():
    scores = torch.zeros(5, len(train.LABELS))
    scores[0, 0] = scores[1, 0] = scores[2, 0] = scores[3, -1] = 20.0
    assert train.proposal_counts(
        scores, torch.tensor([0, 1, len(train.LABELS) - 1, 0, 0])
    ) == (1, 2)

    def record(bad, good, loss):
        return dict(validation=dict(wrong_calls=bad, correct_calls=good, loss=loss))

    choices = [
        record(2, 10, 0.1),
        record(0, 0, 0.2),
        record(0, 5, 0.4),
        record(0, 5, 0.3),
    ]
    assert min(choices, key=lambda r: train.selection_key(r, False)) == choices[0]
    assert min(choices, key=lambda r: train.selection_key(r, True)) == choices[-1]


def test_exclude_whole_bound_pair_and_preserve_legacy_data(
    tmp_path, code_tokenizer, monkeypatch
):
    source = tmp_path / "source"
    source.mkdir()
    splits = {}
    for part, verb in [("train", "Total"), ("validation", "Sum")]:
        path = source / (part + ".jsonl")
        request, _ = route_input(verb + " the column `charge`.")
        row = dict(request=request, answer=json.dumps(decision("sum")))
        path.write_text(json.dumps(row) + "\n")
        splits[part] = dict(sha256=pairs.sha256(path), rows=1)
    (source / "source.json").write_text(
        json.dumps(
            dict(
                tokenizer=code_tokenizer.fingerprint,
                tool_prompt=pairs.ROUTE,
                splits=splits,
            )
        )
    )
    exclude = tmp_path / "exclude.json"
    exclude.write_text(json.dumps([dict(prompt="Show the THIRD highest `cost`!")]))

    def contrasts(validation, rng):
        yield "max", "Show the highest @.", "Show the third highest @."
        prefix = "Please" if validation else "Now"
        yield (
            "min",
            prefix + " get the minimum @.",
            prefix + " get the second lowest @.",
        )

    monkeypatch.setattr(pairs, "contrasts", contrasts)
    dest = tmp_path / "dest"
    report = pairs.build(source, dest, code_tokenizer, [exclude])
    rows = train.dataset(dest, code_tokenizer)
    for name, items in rows.items():
        assert report["splits"][name]["pairs"] == 1
        assert [train.LABELS[n] for _, n in items] == ["sum", "min", "clarify"]
    with pytest.raises(FileExistsError):
        pairs.build(source, dest, code_tokenizer, [exclude])
    path.write_text("{}")
    with pytest.raises(ValueError, match="Changed tool source"):
        pairs.build(source, tmp_path / "tampered", code_tokenizer, [exclude])
