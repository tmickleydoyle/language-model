"""A learned decoder action: emit one vocabulary token or copy an input span."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from language_model.model.gpt import IGNORE_INDEX


class SpanCopy(nn.Module):
    """Score input boundaries from the current decoder state. No text parsing."""

    def __init__(self, width, dim=64):
        super().__init__()
        self.dim = dim
        self.gate = nn.Linear(width, 1)
        self.query = nn.Linear(width, 2 * dim)
        self.context = nn.Linear(width, 2 * dim, bias=False)
        self.neighbor = nn.Linear(width, 2 * dim, bias=False)

    def keys(self, hidden, embeddings, lengths):
        # Only the supplied input may contribute source keys. In particular the
        # right neighbor of the last input token must not be the first answer.
        valid = torch.arange(hidden.size(1), device=hidden.device) < lengths[:, None]
        raw = F.rms_norm(embeddings, (embeddings.size(-1),))
        outer = self.neighbor(raw).masked_fill(~valid.unsqueeze(-1), 0)
        left, right = outer.chunk(2, dim=-1)
        before = F.pad(left[:, :-1], (0, 0, 1, 0))
        after = F.pad(right[:, 1:], (0, 0, 0, 1))
        key = self.context(hidden) + torch.cat([before, after], dim=-1)
        return key.unflatten(-1, (2, self.dim)), valid

    def forward(self, states, keys, valid, batch):
        """Start and inclusive end scores for selected queries in a ragged batch."""
        q = self.query(states).unflatten(-1, (2, self.dim))
        scores = torch.einsum("nhd,nshd->nhs", q, keys[batch]) / math.sqrt(self.dim)
        return scores.masked_fill(~valid[batch, None], -torch.inf)


def actions(ids, targets, focus):
    """Keep only whole, contiguous, token-exact copies; otherwise train normal CE."""
    first = int((targets == IGNORE_INDEX).sum())
    result = []
    links = focus.links
    i = 0
    while i < len(links):
        query, start = links[i]
        j = i + 1
        while j < len(links) and links[j][0] == query + j - i:
            j += 1
        end = start + j - i
        if (
            not first <= query < query + j - i <= len(ids) - 1
            or not 0 <= start <= first
        ):
            raise ValueError("Copy outside prompt or answer")
        if end <= first + 1 and torch.equal(
            ids[start:end], targets[query : query + j - i]
        ):
            result.append((query - first, start, end - 1))
        i = j
    return tuple(result)


def loss(head, hidden, embeddings, mask, plans, correct=None):
    """Teacher-forced gate and boundary losses. Interior tokens consume no action."""
    lengths = mask.long().argmax(1) + 1
    sizes = mask.sum(1)
    gate = head.gate(hidden[mask]).squeeze(-1)
    labels = torch.zeros_like(gate)
    events = []
    offset = 0
    for row, (plan, size) in enumerate(zip(plans, sizes.tolist(), strict=True)):
        for position, start, end in plan:
            index = offset + position
            labels[index] = 1
            labels[index + 1 : index + end - start + 1] = -1
            events.append((row, index, start, end))
        offset += size
    keep = labels >= 0
    gate_loss = F.binary_cross_entropy_with_logits(gate[keep], labels[keep])
    if correct is not None:
        correct &= gate < 0
        correct[~keep] = True
    if not events:
        return gate_loss
    batch, indices, starts, ends = torch.tensor(events, device=gate.device).T
    keys, valid = head.keys(hidden, embeddings, lengths)
    scores = head(hidden[mask][indices], keys, valid, batch)
    if correct is not None:
        a, b = boundaries(scores)
        correct[indices] = (gate[indices] >= 0) & (a == starts) & (b == ends)
    start_loss = F.cross_entropy(scores[:, 0], starts)
    end_loss = F.cross_entropy(scores[:, 1], ends)
    return gate_loss + (start_loss + end_loss) / 2


def boundaries(scores):
    starts = scores[:, 0].argmax(-1)
    earlier = torch.arange(scores.size(-1), device=starts.device) < starts[:, None]
    ends = scores[:, 1].masked_fill(earlier, -torch.inf).argmax(-1)
    return starts, ends


class SpanDecoder:
    """Per-request state for greedy generation. Copied tokens still enter the KV cache."""

    def __init__(self, model, inputs):
        self.head = model.span_copy
        self.prompts = [torch.tensor(ids) for ids, _, _ in inputs]
        self.lengths = torch.tensor([len(ids) for ids in self.prompts])
        self.embeddings = model.token_embedding(
            pad_sequence(self.prompts, batch_first=True)
        )
        self.hidden = torch.zeros_like(self.embeddings)
        self.pending = [[] for _ in inputs]

    def choose(self, model, tokens, cache, active, position):
        states, _ = model._hidden_states(tokens, cache)
        left = position - tokens.size(1)
        if left < self.hidden.size(1):
            self.hidden[active, left:position] = states
        current = states[:, -1]
        choices = model.lm_head(current).argmax(-1).tolist()
        copying = (self.head.gate(current).squeeze(-1) >= 0).tolist()
        queries = []
        for row, index in enumerate(active):
            if position < len(self.prompts[index]):
                continue
            if self.pending[index]:
                choices[row] = self.pending[index].pop()
            elif copying[row]:
                queries.append(row)
        if queries:
            keys, valid = self.head.keys(self.hidden, self.embeddings, self.lengths)
            source = torch.tensor([active[row] for row in queries])
            scores = self.head(current[queries], keys, valid, source)
            starts, ends = boundaries(scores)
            for row, i, a, b in zip(
                queries, source.tolist(), starts.tolist(), ends.tolist(), strict=True
            ):
                self.pending[i] = self.prompts[i][a : b + 1].tolist()[::-1]
                choices[row] = self.pending[i].pop()
        return choices
