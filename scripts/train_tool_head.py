#!/usr/bin/env python3
"""Distill the closed analytics action vocabulary at the scratch embedding layer."""

import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.tokenizer_hf import HFTokenizer
from language_model.training.lm_trainer import load_checkpoint, save_checkpoint
from scripts.distill_analyst import write_json
from scripts.distill_common import normalized
from scripts.download_python_data import sha256
from scripts.prepare_practice import SEED
from scripts.prepare_tool_calls import OPERATIONS, ROUTE, decision
from scripts.train_python import GIB, vm_bytes

LABELS = (*OPERATIONS.values(), "describe_dataset", "python", "clarify")
CUTOFF = 0.70
LIMIT = 96
BATCH = 64
EPOCHS = 6


class ToolHead(nn.Module):
    """Project the frozen token vectors and pool local context across the question."""

    def __init__(self, width):
        super().__init__()
        self.project = nn.Linear(width, 64)
        self.context = nn.Conv1d(64, 96, 3, padding=1)
        self.out = nn.Sequential(nn.Dropout(0.15), nn.Linear(96, len(LABELS)))

    def forward(self, table, ids):
        mask = ids.eq(-1)
        # Project each distinct wordpiece only once per minibatch. Negative
        # padding is not a token, and cannot win the max at the right edge.
        unique, inverse = ids.clamp_min(0).unique(return_inverse=True)
        x = F.gelu(self.project(table[unique]))[inverse]
        x = x.masked_fill(mask.unsqueeze(-1), 0).transpose(1, 2)
        hidden = F.gelu(self.context(x)).masked_fill(mask.unsqueeze(1), -torch.inf)
        return self.out(hidden.amax(dim=2))


def embedding(path, tokenizer):
    # Read only the input tensor, then release the mmap. No decoder allocation.
    state = load_checkpoint(path)
    tokenizer.check_fingerprint(state["tokenizer"], str(path))
    if state.get("imported_from") or not state["config"].get("tie_embeddings"):
        raise ValueError("Expected a scratch checkpoint with tied weights")
    table = state["model_state_dict"]["token_embedding.weight"].detach()
    if table.shape != (tokenizer.vocab_size, state["config"]["n_embd"]):
        raise ValueError("Unexpected embedding shape")
    return F.layer_norm(table, (table.shape[1],))


def encode(tokenizer, prompt):
    if not prompt.startswith(ROUTE):
        raise ValueError("Unknown routing instruction")
    return tokenizer.encode_literal(prompt[len(ROUTE) :].lower().strip())


class Selector:
    """Decode only a predefined action, leaving column binding and dispatch to the host."""

    def __init__(self, checkpoint, parent, tokenizer):
        state = load_checkpoint(checkpoint)
        meta = state["meta"]
        if (
            tuple(meta["labels"]) != LABELS
            or meta["cutoff"] != CUTOFF
            or meta["parent"] != sha256(parent)
        ):
            raise ValueError("Incompatible selector or parent")
        tokenizer.check_fingerprint(meta["tokenizer"], str(checkpoint))
        self.tokenizer = tokenizer
        self.table = embedding(parent, tokenizer)
        self.head = ToolHead(self.table.shape[1])
        self.head.load_state_dict(state["head"])
        self.head.eval()

    @torch.inference_mode()
    def predict(self, prompt):
        ids = encode(self.tokenizer, prompt)
        if not 0 < len(ids) <= LIMIT:
            return "clarify", 0.0
        logits = self.head(self.table, torch.tensor([ids]))
        confidence, idx = logits.softmax(dim=-1)[0].max(dim=0)
        if not torch.isfinite(confidence):
            return "clarify", 0.0
        return LABELS[idx.item()], confidence.item()

    def action(self, prompt):
        label, confidence = self.predict(prompt)
        return decision(label if confidence >= CUTOFF else "clarify")


def dataset(folder, tokenizer):
    info = json.loads((folder / "source.json").read_text())
    tokenizer.check_fingerprint(info["tokenizer"], str(folder))
    if info["tool_prompt"] != ROUTE:
        raise ValueError("Wrong routing task")
    targets = [decision(label) for label in LABELS]
    seen = set()
    splits = {}
    for name in ("train", "validation"):
        path = folder / (name + ".jsonl")
        meta = info["splits"][name]
        if sha256(path) != meta["sha256"]:
            raise ValueError("Tool split changed")
        rows = []
        with path.open(encoding="utf-8") as stream:
            for item in map(json.loads, stream):
                prompt = item["request"]["prompt"]
                tokens = encode(tokenizer, prompt)
                key = normalized(prompt)
                if key in seen or not 0 < len(tokens) <= LIMIT:
                    raise ValueError("Repeated or oversized tool request")
                seen.add(key)
                index = targets.index(json.loads(item["answer"]))
                rows.append((torch.tensor(tokens), index))
        if not rows or len(rows) != meta["rows"]:
            raise ValueError("Missing tool rows")
        splits[name] = rows
    return splits


def selection_key(record, precision_first):
    validation = record["validation"]
    if precision_first:
        # Measure proposals before any host veto. Break ties in favor of
        # useful coverage, then loss, then the earlier epoch.
        return (
            validation["wrong_calls"],
            -validation["correct_calls"],
            validation["loss"],
        )
    return (validation["loss"],)


def proposal_counts(logits, labels):
    confidence, predicted = logits.softmax(dim=-1).max(dim=-1)
    proposed = (confidence >= CUTOFF) & (predicted < len(OPERATIONS))
    matched = predicted.eq(labels)
    return int((proposed & matched).sum()), int((proposed & ~matched).sum())


def epoch(head, table, rows, guard, optimizer=None):
    head.train(optimizer is not None)
    total = correct = 0
    valid = wrong = 0
    for start in range(0, len(rows), BATCH):
        if start % (16 * BATCH) == 0:
            guard()
        tokens, labels = zip(*rows[start : start + BATCH], strict=True)
        ids = pad_sequence(tokens, batch_first=True, padding_value=-1)
        y = torch.tensor(labels)
        with torch.set_grad_enabled(optimizer is not None):
            logits = head(table, ids)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite routing loss")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    head.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
        total += loss.item() * len(labels)
        correct += int((logits.argmax(dim=1) == y).sum())
        if optimizer is None:
            hits, misses = proposal_counts(logits, y)
            valid += hits
            wrong += misses
    result = dict(loss=total / len(rows), correct=correct, rows=len(rows))
    if optimizer is None:
        result.update(correct_calls=valid, wrong_calls=wrong)
    return result


def run(data, parent, tokenizer, output, *, precision_first=False):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    rng = random.Random(SEED)
    initial = vm_bytes() if sys.platform == "darwin" else None
    if initial and initial["Pages free"] + initial["File-backed pages"] < 12 * GIB:
        raise MemoryError("Need 12 GiB headroom")
    if shutil.disk_usage(data).free < 24 * GIB:
        raise RuntimeError("Need 24 GiB disk headroom")

    def guard():
        if (output / "STOP").exists() or (output.parent / "STOP").exists():
            raise InterruptedError("Stopped routing experiment")
        if initial and vm_bytes()["Swapouts"] - initial["Swapouts"] > 128 * 1024**2:
            raise MemoryError("Swap increased more than 128 MiB")

    guard()
    tok = HFTokenizer(str(tokenizer))
    table = embedding(parent, tok)
    rows = dataset(data, tok)
    head = ToolHead(table.shape[1])
    opt = torch.optim.AdamW(head.parameters(), lr=0.001)
    meta = dict(
        parent=sha256(parent),
        tokenizer=tok.fingerprint,
        source=sha256(data / "source.json"),
        labels=LABELS,
        cutoff=CUTOFF,
        seed=SEED,
        epochs=EPOCHS,
        batch=BATCH,
        trainable=sum(p.numel() for p in head.parameters()),
        train=len(rows["train"]),
        validation=len(rows["validation"]),
    )
    if precision_first:
        meta["selection"] = "precision_first"
    output.mkdir(exist_ok=False, parents=True)
    write_json(output / "run.json", meta)
    print("Run:", meta, flush=True)
    history = []
    best = None
    for step in range(1, EPOCHS + 1):
        start = time.monotonic()
        rng.shuffle(rows["train"])
        train = epoch(head, table, rows["train"], guard, opt)
        val = epoch(head, table, rows["validation"], guard)
        record = dict(
            epoch=step,
            updates=math.ceil(len(rows["train"]) / BATCH) * step,
            train=train,
            validation=val,
            seconds=round(time.monotonic() - start, 2),
        )
        history.append(record)
        print("Measured:", record, flush=True)
        key = selection_key(record, precision_first)
        if best is None or key < best:
            best = key
            save_checkpoint(
                output / "best_head.pth",
                dict(meta=meta, epoch=step, head=head.state_dict()),
            )
    write_json(
        output / "metrics.json",
        dict(
            history=history,
            selected_epoch=min(
                history, key=lambda h: selection_key(h, precision_first)
            )["epoch"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "parent", "tokenizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--precision-first",
        action="store_true",
        help="Minimize wrong aggregate proposals on validation before maximizing coverage",
    )
    run(**vars(parser.parse_args()))
