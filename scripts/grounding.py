"""Decoder supervision for matched identifier and calculation changes."""

import math
import re
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

from language_model.model.gpt import IGNORE_INDEX


@dataclass(frozen=True)
class Target:
    grid: str
    copies: tuple[int, ...]
    choice: int
    links: tuple[tuple[int, int], ...] = ()


def answer_segments(answer, cuts):
    """Optionally keep a preceding space out of the first identifier token.

    A quoted name has no leading space in the prompt. Segment only the
    training target, e.g. ["def ", "run(values): ..."]. The decoder must
    still generate the space, and the decoded Python is unchanged.
    """
    start = 0
    for cut in cuts:
        if not (
            type(cut) is int
            and start < cut < len(answer)
            and answer[cut - 1] == " "
            and answer[cut].isidentifier()
        ):
            raise ValueError("Invalid answer token boundary")
        yield start, answer[start:cut]
        start = cut
    yield start, answer[start:]


def copy_spans(tok, answer, names, *, cuts=()):
    # Encoding a name in isolation loses e.g. the leading space in `def foo`.
    # Match complete identifiers, then include every intersecting BPE token.
    spans = [m for m in re.finditer(r"\b\w+\b", answer) if m[0] in names]
    offsets = (
        (base + left, base + right)
        for base, part in answer_segments(answer, cuts)
        for left, right in tok.literal_offsets(part)
    )
    for i, (left, right) in enumerate(offsets):
        for match in spans:
            if left < match.end() and right > match.start():
                yield i, match[0], max(0, left - match.start())
                break


def copy_positions(tok, answer, names):
    return tuple(i for i, _, _ in copy_spans(tok, answer, names))


def copy_links(tok, prompt_ids, spans):
    """Map each next-token query to the corresponding character in the input."""
    # Use the actual encoded input, preserving positions of ChatML/FIM controls
    # even when they decode to empty strings. Never look in the answer.
    pieces = [tok.decode([i]) for i in prompt_ids]
    if "".join(pieces) != tok.decode(prompt_ids):
        raise ValueError("Cannot align split characters in copy prompt")
    text = "".join(piece or "\n" for piece in pieces)
    positions = [i for i, piece in enumerate(pieces) for _ in (piece or "\n")]
    # Prefer the supplied signature over its earlier mention in a comment.
    starts = {m[0]: m.start() for m in re.finditer(r"\b\w+\b", text)}
    links = []
    for index, name, offset in spans:
        if name not in starts:
            raise ValueError("Copied identifier absent from encoded input")
        source = positions[starts[name] + offset]
        links.append((len(prompt_ids) - 1 + index, source))
    return tuple(links)


class CopyAttention:
    """Supervise one native query head per KV group at copy positions only."""

    def __init__(self, targets):
        self.links = [torch.tensor(t.links, dtype=torch.long) for t in targets]

    def __call__(self, q, k):
        groups, length, dim = k.shape[1:]
        q = q[:, :: q.size(1) // groups]
        pairs = pad_sequence(self.links, batch_first=True, padding_value=-1)
        query, source = pairs.to(q.device).unbind(-1)
        mask = query >= 0
        # Keep padded queries finite, then give them zero weight. All real
        # queries compete with the entire causal history, not just the prompt.
        query = query.clamp_min(0)
        index = query[:, None, :, None].expand(-1, groups, -1, dim)
        scores = q.gather(2, index).float() @ k.float().transpose(-1, -2)
        scores = scores / math.sqrt(dim)
        future = torch.arange(length, device=q.device) > query[:, None, :, None]
        log_probs = scores.masked_fill(future, -torch.inf).log_softmax(-1)
        key = source.clamp_min(0)[:, None, :, None].expand(-1, groups, -1, 1)
        selected = log_probs.gather(-1, key).squeeze(-1)
        # Average across heads and links within each response, then responses.
        weights = mask / mask.sum(1, keepdim=True)
        self.loss = -(selected.mean(1) * weights).sum(1).mean()
        self.mass = (selected.detach().exp().mean(1) * weights).sum(1)


def swapped(request, old, new):
    pattern = re.compile(rf"(?<!\w){re.escape(old)}(?!\w)")
    return {k: pattern.sub(new, v) for k, v in request.items()}


def check_holdout(records, splits):
    """Check that each novel grid changes only names and shares no training words."""
    from scripts.prepare_grounding import held_name

    words = {
        word
        for i in splits["train"]
        for key in ("name", "fixed")
        if (name := records[i][key])
        for word in name.split("_")
    }
    validation = [records[i] for i in splits["validation"]]
    if len(validation) % 8:
        raise ValueError("Incomplete validation grid pair")
    for start in range(0, len(validation), 8):
        for i in range(start, start + 4):
            row, other = validation[i], validation[i + 4]
            expected = dict(row, grid=row["grid"].replace("validation-", "novel-"))
            for key in ("name", "fixed"):
                if old := row[key]:
                    new = held_name(old)
                    if set(new.split("_")) & words:
                        raise ValueError("Training identifier word in novel grid")
                    expected[key] = new
                    expected["request"] = swapped(expected["request"], old, new)
                    expected["answer"] = expected["answer"].replace(old, new)
            if not row["grid"].startswith("validation-") or other != expected:
                raise ValueError("Mismatched validation grid pair")


def targets(records, rows, splits, tok, *, attention=False, repeat_train=False):
    """Locate answer-relative positions, never comparing across splits."""
    result = {}
    used_names = set()
    used_pairs = set()
    for split, indices in splits.items():
        schema_names = set()
        grids = defaultdict(list)
        for i in indices:
            grids[records[i]["grid"]].append(i)
        pairs = set()
        for grid, group in grids.items():
            cells = {(records[i]["name"], records[i]["operation"]): i for i in group}
            names = {name for name, _ in cells}
            ops = {op for _, op in cells}
            fixed = {records[i]["fixed"] for i in group}
            if not (
                len(group) == len(cells) == 4
                and len(names) == len(ops) == 2
                and len(fixed) == 1
            ):
                raise ValueError("Expected a complete two-name by two-operation grid")
            identifiers = names | (fixed - {None})
            if names & fixed or not all(n.isidentifier() for n in identifiers):
                raise ValueError("Invalid grid identifiers")
            pair = tuple(sorted(ops))
            if identifiers & used_names or pair in used_pairs:
                raise ValueError("Repeated identifier or held-out operation pair")
            # Multiple whole-column contrasts can use the same tool schema.
            # Even then, reserve all training names against validation.
            if (
                repeat_train
                and split == "train"
                and names == {"field1", "field2"}
                and fixed == {None}
                and all(records[i]["skill"] == "bridge" for i in group)
            ):
                schema_names.update(identifiers)
            elif identifiers & schema_names:
                raise ValueError("Repeated schema identifier outside tool contrasts")
            else:
                used_names.update(identifiers)
            pairs.add(pair)
            for (name, op), i in cells.items():
                (other,) = names - {name}
                (alternative,) = ops - {op}
                j = cells[name, alternative]
                row = records[i]
                renamed = records[cells[other, op]]
                changed = records[j]
                answer, request = row["answer"], row["request"]
                ids, left, _ = rows[i]
                prefix_size = int((left == IGNORE_INDEX).sum()) + 1
                prompt_ids = ids[:prefix_size].tolist()
                prompt = tok.decode(prompt_ids)
                if (
                    name not in prompt
                    or row["phrase"] not in prompt
                    or name not in answer
                    or swapped(request, name, other) != renamed["request"]
                    or answer.replace(name, other) != renamed["answer"]
                    or swapped(request, row["phrase"], changed["phrase"])
                    != changed["request"]
                ):
                    raise ValueError("Expected isolated name and operation changes")
                # The first different target has an identical answer prefix.
                # Later differences could just be consequences of this choice.
                right = rows[j][1]
                a = left[left != IGNORE_INDEX].tolist()
                b = right[right != IGNORE_INDEX].tolist()
                choice = next(
                    (k for k, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
                    None,
                )
                spans = list(
                    copy_spans(
                        tok, answer, identifiers, cuts=row.get("answer_cuts", ())
                    )
                )
                copies = tuple(k for k, _, _ in spans)
                if not copies or choice is None:
                    raise ValueError("Missing copy or calculation target")
                links = copy_links(tok, prompt_ids, spans) if attention else ()
                result[i] = Target(grid, copies, choice, links)
        used_names.update(schema_names)
        used_pairs.update(pairs)
    return result


def weights(rows, indices, focus, mix):
    """Retain full-response CE; divide extra mass equally between the axes."""
    result = {}
    for i in indices:
        size = int((rows[i][1] != IGNORE_INDEX).sum())
        w = torch.full((size,), (1 - mix) / size)
        target = focus[i]
        w[list(target.copies)] += mix / (2 * len(target.copies))
        w[target.choice] += mix / 2
        result[i] = w
    return result


def counts(focus, hits, mass):
    # Individual hits use reference history. Only all positions correct (stop
    # included) implies the reference is the model's greedy token sequence.
    exact = copies = choices = 0
    grids = defaultdict(int)
    for i, correct in hits.items():
        target = focus[i]
        copies += all(correct[j] for j in target.copies)
        choices += correct[target.choice]
        exact += all(correct)
        grids[target.grid] += all(correct)
    metrics = dict(
        validation_examples=len(hits),
        copy_exact=copies,
        operation_choice=choices,
        exact=exact,
        grids=len(grids),
        grids_exact=sum(n == 4 for n in grids.values()),
    )
    if mass is not None:
        metrics["attention_mass"] = sum(mass[i] for i in hits) / len(hits)
    return metrics


def measure(focus, hits, mass=None):
    metrics = counts(focus, hits, mass)
    novel = {i: x for i, x in hits.items() if focus[i].grid.startswith("novel-")}
    if novel:
        metrics["novel"] = counts(focus, novel, mass)
        metrics["recombined"] = counts(
            focus, {i: x for i, x in hits.items() if i not in novel}, mass
        )
    return metrics
