#!/usr/bin/env python3
"""Fit the top two scratch blocks on short standalone script completions."""

import argparse
import json
import logging
import math
import random
import shutil
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.model.gpt import ARCH_VERSION, IGNORE_INDEX
from language_model.tokenizer_hf import HFTokenizer
from language_model.training.lm_trainer import (
    cosine_lr,
    load_checkpoint,
    save_checkpoint,
)
from scripts import grounding, span_copy
from scripts.complete_python import adapter_layers, request_ids
from scripts.distill_analyst import write_json
from scripts.download_python_data import sha256
from scripts.prepare_practice import SEED
from scripts.train_distillation import features, load_parent
from scripts.train_python import GIB, vm_bytes

DEPTH = 2
EPOCHS = 12
RATE = 1e-4
BATCH = 12
MAX_POSITIONS = 1536
CHUNK_STEPS = 384
VALIDATION_SIZE = 256


def encode(row, tok, limit):
    request = row["request"]
    prompt, stop = request_ids(tok, request, limit)
    answer = [
        token
        for _, part in grounding.answer_segments(
            row["answer"], row.get("answer_cuts", ())
        )
        for token in tok.encode_literal(part)
    ]
    if not answer or len(prompt) + len(answer) + 1 > limit:
        raise ValueError("Empty or oversized completion")
    return torch.tensor(prompt + answer), torch.tensor(
        [IGNORE_INDEX] * (len(prompt) - 1) + answer + [stop]
    )


def read_data(data, tok, limit, *, records=None):
    report = json.loads((data / "source.json").read_text())
    tok.check_fingerprint(report["tokenizer"], str(data))
    rows = []
    seen = set()
    splits = {}
    positions = 0
    for name in ("train", "validation"):
        path = data / (name + ".jsonl")
        if sha256(path) != report["splits"][name]["sha256"]:
            raise ValueError(f"Changed practice split: {name}")
        start = len(rows)
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                ids, labels = encode(row, tok, limit)
                if records is not None:
                    records.append(row)
                key = tuple(ids[: int((labels == IGNORE_INDEX).sum()) + 1].tolist())
                if key in seen:
                    raise ValueError("Repeated agent input")
                seen.add(key)
                rows.append((ids, labels, positions))
                positions += len(ids)
        if len(rows) == start:
            raise ValueError("Empty practice split")
        splits[name] = range(start, len(rows))
    return rows, splits, positions


def batches(rows, indices, epoch):
    # Nearby lengths limit right padding. Shuffle within bins and then across
    # batches, not across token positions; every example is visited once.
    rng = random.Random(SEED + epoch)
    order = list(indices)
    rng.shuffle(order)
    order.sort(key=lambda i: len(rows[i][0]) // 16)
    result = []
    group = []
    for i in order:
        width = max(len(rows[j][0]) for j in [*group, i])
        if group and (len(group) == BATCH or (len(group) + 1) * width > MAX_POSITIONS):
            result.append(group)
            group = []
        group.append(i)
    if group:
        result.append(group)
    rng.shuffle(result)
    return result


@torch.no_grad()
def cache_features(model, rows, positions, output, guard):
    # File-backed to let the OS reclaim pages during training. Only real
    # positions are cached. Causal attention cannot see the right padding.
    width = model.config.n_embd
    if output is None:
        cache = torch.empty(positions, width, dtype=torch.float32)
    else:
        path = output / "features.f32"
        digest = output / "features.json"
        if digest.exists() and sha256(path) != json.loads(digest.read_text())["sha256"]:
            raise ValueError("Frozen state cache changed")
        cache = torch.from_file(
            str(path), shared=True, size=positions * width, dtype=torch.float32
        ).view(positions, width)
    if output is None or not digest.exists():
        groups = batches(rows, range(len(rows)), 0)
        for index, group in enumerate(groups, 1):
            guard()
            x = pad_sequence([rows[i][0] for i in group], batch_first=True)
            hidden = features(model, x, depth=DEPTH)
            for i, state in zip(group, hidden, strict=True):
                ids, _, offset = rows[i]
                cache[offset : offset + len(ids)].copy_(state[: len(ids)])
            if index % 10 == 0 or index == len(groups):
                logging.info("Cache %d/%d", index, len(groups))
        if output is not None:
            write_json(digest, dict(sha256=sha256(path)))
    return cache


def branch_weights(rows, indices, factor):
    """Emphasize choices after shared answer prefixes, not repeated boilerplate."""
    answers = {}
    weights = {}
    for i in indices:
        labels = rows[i][1]
        answers[i] = labels[labels != IGNORE_INDEX].tolist()
        weights[i] = torch.ones(len(answers[i]))
    # Partition by one more token at a time. Once a prefix is unique, its
    # remaining targets (including the stop token) keep their usual weight.
    pending = [(0, list(answers))]
    while pending:
        depth, group = pending.pop()
        children = {}
        for i in group:
            if depth < len(answers[i]):
                children.setdefault(answers[i][depth], []).append(i)
        for child in children.values():
            if len(children) > 1:
                for i in child:
                    weights[i][depth] = factor
            if len(child) > 1:
                pending.append((depth + 1, child))
    return {i: w / w.sum() for i, w in weights.items()}


def objective(
    model,
    rows,
    group,
    cache,
    token_weights=None,
    *,
    hits=None,
    attention=None,
    plans=None,
):
    contexts = []
    labels = []
    for i in group:
        ids, target, start = rows[i]
        contexts.append(ids if cache is None else cache[start : start + len(ids)])
        labels.append(target)
    hidden = pad_sequence(contexts, batch_first=True)
    if cache is None:
        hidden = features(model, hidden, depth=DEPTH)
    targets = pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
    for layer in model.blocks[-DEPTH:-1]:
        hidden = layer(hidden)[0]
    hidden = model.blocks[-1](hidden, observe_qk=attention)[0]
    mask = targets != IGNORE_INDEX
    if plans is None:
        logits = model.lm_head(model.norm(hidden[mask]))
    else:
        hidden = model.norm(hidden)
        logits = model.lm_head(hidden[mask])
    # Only project supervised positions. Average within responses so a long
    # function does not swamp an expression-sized infill.
    lengths = mask.sum(1)
    expected = targets[mask]
    losses = F.cross_entropy(logits, expected, reduction="none")
    correct = logits.argmax(-1) == expected if hits is not None else None
    auxiliary = 0.0
    if plans is not None:
        ids = pad_sequence([rows[i][0] for i in group], batch_first=True)
        action_loss = span_copy.loss(
            model.span_copy,
            hidden,
            model.token_embedding(ids),
            mask,
            [plans[i] for i in group],
            correct,
        )
        # Keep ordinary, unweighted token CE for validation and tie-breaking.
        if hits is None:
            auxiliary = action_loss
    if hits is not None:
        results = correct.split(lengths.tolist())
        hits.update((i, x.tolist()) for i, x in zip(group, results, strict=True))
    if token_weights is None:
        weights = lengths.reciprocal().repeat_interleave(lengths)
    else:
        weights = torch.cat([token_weights[i] for i in group])
    return (losses * weights).sum() / len(group) + auxiliary


def schedule(rows, splits, stream, epochs=None):
    if not stream:
        return [
            batches(rows, splits["train"], i + 1) for i in range(epochs or EPOCHS)
        ], list(splits["validation"])
    # Exactly once, including the final partial batch. A resumable interval
    # is a slice of the shuffled epoch, not another pass through the corpus.
    order = batches(rows, splits["train"], 1)
    valid = list(splits["validation"])
    random.Random(SEED).shuffle(valid)
    return [
        order[i : i + CHUNK_STEPS] for i in range(0, len(order), CHUNK_STEPS)
    ], valid[:VALIDATION_SIZE]


def validation_cache(model, rows, indices, guard):
    local = []
    size = 0
    for index in indices:
        ids, targets, _ = rows[index]
        local.append((ids, targets, size))
        size += len(ids)
    cached = torch.empty(size, model.config.n_embd)
    groups = batches(local, range(len(local)), 0)
    for group in groups:
        guard()
        ids = pad_sequence([local[i][0] for i in group], batch_first=True)
        for i, state in zip(group, features(model, ids, depth=DEPTH), strict=True):
            x, _, offset = local[i]
            cached[offset : offset + len(x)].copy_(state[: len(x)])
    return local, groups, cached


def selection_key(metrics):
    if "grids_exact" not in metrics:
        return (metrics["validation"],)
    # Success on familiar parts alone should never beat transfer on both.
    buckets = (metrics,)
    if "novel" in metrics:
        buckets = (metrics["novel"], metrics["recombined"])
    return (
        -min(b["grids_exact"] for b in buckets),
        -min(b["exact"] for b in buckets),
        -min(min(b["copy_exact"], b["operation_choice"]) for b in buckets),
        -metrics["grids_exact"],
        -metrics["exact"],
        metrics["validation"],
    )


def fit(model, rows, splits, cache, output, meta, guard, resume, focus=None):
    params = [p for p in model.parameters() if p.requires_grad]
    plans = None
    modules = [*model.blocks[-DEPTH:], model.norm]
    if meta.get("span_copy"):
        modules.append(model.span_copy)
        plans = {
            i: span_copy.actions(ids, labels, focus[i])
            for i, (ids, labels, _) in enumerate(rows)
        }
        for split, indices in splits.items():
            count = sum(len(plans[i]) for i in indices)
            if not count:
                raise ValueError("No token-exact identifier spans")
            logging.info("%s: %d token-exact spans", split, count)
    optimizer = torch.optim.AdamW(params, lr=RATE, weight_decay=0.01, foreach=False)
    stream = cache is None
    # Streaming contrast grids need original indices for the span plans,
    # attention links and validation groups. Evaluate the entire split once,
    # without materializing its features or remapping a partial grid.
    whole_pass = stream and focus is not None
    if whole_pass:
        groups = [batches(rows, splits["train"], 1)]
        indices = list(splits["validation"])
    else:
        groups, indices = schedule(rows, splits, stream, meta["epochs"])
    total = sum(map(len, groups))
    token_weights = None
    copy_weight = meta.get("copy_attention_weight", 0.0)

    def observer(group):
        if copy_weight:
            return grounding.CopyAttention(focus[i] for i in group)
        return None

    if "branch_weight" in meta:
        token_weights = branch_weights(rows, splits["train"], meta["branch_weight"])
    if meta.get("grounding_mix"):
        token_weights = grounding.weights(
            rows, splits["train"], focus, meta["grounding_mix"]
        )
    if stream and not whole_pass:
        val_rows, valid, val_cache = validation_cache(model, rows, indices, guard)
    else:
        val_rows, valid, val_cache = rows, batches(rows, indices, 0), cache
    latest = output / "latest_tail.pth"
    best = output / "best_tail.pth"
    history = []
    step = 0
    tail = torch.nn.ModuleList(modules)
    if resume and latest.exists():
        state = load_checkpoint(latest)
        if state["meta"] != meta:
            raise ValueError("Wrong resume checkpoint")
        tail.load_state_dict(state["tail"])
        optimizer.load_state_dict(state["optimizer"])
        step, history = state["step"], state["history"]
        del state
    if step != sum(map(len, groups[: len(history)])):
        raise ValueError("Inconsistent resume position")
    for epoch in range(len(history), len(groups)):
        start = time.monotonic()
        running = 0.0
        alignment = 0.0
        for group in groups[epoch]:
            guard()
            lr = cosine_lr(step + 1, max(1, total // 20), total, RATE, 0.1)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            attention = observer(group)
            loss = objective(
                model,
                rows,
                group,
                cache,
                token_weights,
                attention=attention,
                plans=plans,
            )
            if attention is not None:
                loss = loss + copy_weight * attention.loss
                alignment += attention.loss.item() * len(group)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite practice loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            running += loss.item() * len(group)
            if step % 20 == 0:
                logging.info(
                    "%s %d step %d/%d loss %.5f lr %.2g",
                    "Chunk" if stream else "Epoch",
                    epoch + 1,
                    step,
                    total,
                    loss.item(),
                    lr,
                )
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            value = 0.0
            hits = {} if focus is not None else None
            mass = {} if copy_weight else None
            for group in valid:
                guard()
                attention = observer(group)
                loss = objective(
                    model,
                    val_rows,
                    group,
                    val_cache,
                    hits=hits,
                    attention=attention,
                    plans=plans,
                )
                if attention is not None:
                    mass.update(zip(group, attention.mass.tolist(), strict=True))
                value += loss.item() * len(group)
            value /= len(indices)
        if not math.isfinite(value):
            raise RuntimeError("Nonfinite validation loss")
        metrics = dict(
            **{"chunk" if stream else "epoch": epoch + 1},
            step=step,
            examples=sum(map(len, groups[epoch])),
            loss=running / sum(map(len, groups[epoch])),
            validation=value,
            seconds=time.monotonic() - start,
        )
        if copy_weight:
            metrics["copy_attention_loss"] = alignment / metrics["examples"]
        if hits is not None:
            metrics.update(grounding.measure(focus, hits, mass))
        logging.info("Measured %s", metrics)
        guard()
        snapshot = dict(meta=meta, step=step, tail=tail.state_dict())
        if not history or selection_key(metrics) < min(map(selection_key, history)):
            save_checkpoint(best, snapshot)
        history.append(metrics)
        if not meta.get("best_only"):
            save_checkpoint(
                latest,
                dict(**snapshot, optimizer=optimizer.state_dict(), history=history),
            )
    del optimizer
    guard()
    chosen = load_checkpoint(best)
    if (
        chosen["meta"] != meta
        or chosen["step"] != min(history, key=selection_key)["step"]
    ):
        raise ValueError("Inconsistent best tail")
    if not meta.get("tail_only"):
        tail.load_state_dict(chosen["tail"])
        # Export the whole model just once, not after every evaluation.
        save_checkpoint(
            output / "best_model.pth",
            dict(
                config=model.config.to_dict(),
                tokenizer=meta["tokenizer"],
                arch_version=ARCH_VERSION,
                model_state_dict=model.state_dict(),
                step=chosen["step"],
                history=history,
                train_config=dict(prompt_format="single-file-python", practice=meta),
            ),
        )
    write_json(
        output / "metrics.json", dict(selected_step=chosen["step"], history=history)
    )
    logging.info("Exported step %d", chosen["step"])


def run(args):
    port = getattr(args, "serve_parent_port", None)
    if port is None:
        return train(args)
    from http.server import HTTPServer

    from scripts.serve_analyst import Handler

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        server.timeout = 0
        return train(args, server)


def train(args, server=None):
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    output = args.output
    initial = vm_bytes() if sys.platform == "darwin" else None
    if initial and initial["Pages free"] + initial["File-backed pages"] < 12 * GIB:
        raise RuntimeError("Need 12 GiB of headroom before starting")

    def guard():
        if (output / "STOP").exists():
            raise InterruptedError("Stopped between batches")
        if server is not None and hasattr(server, "analyst"):
            # No worker thread: finish a single pending request before the next
            # step. Training and generation share the same frozen layers.
            server.handle_request()
        if initial and vm_bytes()["Swapouts"] - initial["Swapouts"] > 128 * 1024**2:
            raise MemoryError("Swap increased more than 128 MiB")

    guard()
    if output.exists() and (not args.resume or (output / "metrics.json").exists()):
        raise FileExistsError(output)
    tok = HFTokenizer(str(args.tokenizer))
    parent_tail = getattr(args, "parent_tail", None)
    init_adapter = getattr(args, "init_adapter", None)
    if init_adapter and parent_tail:
        raise ValueError("Choose one parent tail or independent adapter")
    epochs = getattr(args, "epochs", None)
    memory_cache = getattr(args, "memory_cache", False)
    if memory_cache and (not initial or getattr(args, "stream", False)):
        raise ValueError("--memory-cache requires cached training and macOS RAM checks")
    factor = getattr(args, "branch_weight", 1.0)
    if not math.isfinite(factor) or factor < 1:
        raise ValueError("Branch weight must be finite and at least 1")
    if epochs is not None and (epochs < 1 or getattr(args, "stream", False)):
        raise ValueError("--epochs requires a positive count and cached training")

    stream = getattr(args, "stream", False)
    mix = getattr(args, "grounding_mix", None)
    copy_weight = getattr(args, "copy_attention_weight", 0.0)
    if not math.isfinite(copy_weight) or copy_weight < 0:
        raise ValueError("Copy attention weight must be finite and nonnegative")
    if copy_weight and mix is None:
        raise ValueError("Copy attention requires --grounding-mix (use 0 for plain CE)")
    spans = getattr(args, "span_copy", False)
    best_only = getattr(args, "best_only", False)
    if best_only and (args.resume or not getattr(args, "tail_only", False)):
        raise ValueError("--best-only needs --tail-only and cannot resume")
    if spans and (mix is None or not getattr(args, "tail_only", False) or server):
        raise ValueError("Span copy needs --grounding-mix, --tail-only and no server")
    source = json.loads((args.data / "source.json").read_text())
    if mix is not None:
        if not 0 <= mix < 1 or factor != 1:
            raise ValueError("Grounding needs 0 <= mix < 1 and no branch weighting")
        if (
            source.get("grounding") not in (1, 2, 3)
            or source.get("column_aliases")
            or source.get("tool_prompt")
        ):
            raise ValueError("Expected literal grounding data")

    def attach(model, tok, depth):
        from scripts.serve_analyst import ParentAnalyst

        server.analyst = ParentAnalyst(model, tok, depth)
        logging.info(
            "Serving frozen parent between batches on http://127.0.0.1:%s/v1",
            server.server_port,
        )

    model, parent_step = load_parent(
        args.parent,
        tok,
        depth=DEPTH,
        tail_path=parent_tail,
        on_parent=attach if server is not None else None,
    )
    records = [] if mix is not None else None
    rows, splits, positions = read_data(
        args.data, tok, model.config.block_size, records=records
    )
    focus = None
    if records is not None:
        if source["grounding"] == 2:
            grounding.check_holdout(records, splits)
        focus = grounding.targets(
            records,
            rows,
            splits,
            tok,
            attention=bool(copy_weight or spans),
            repeat_train=source["grounding"] == 3,
        )
        del records
    meta = dict(
        parent=sha256(args.parent),
        parent_step=parent_step,
        source=sha256(args.data / "source.json"),
        tokenizer=tok.fingerprint,
        seed=SEED,
        epochs=1 if stream else epochs or EPOCHS,
        rate=RATE,
        batch=BATCH,
        max_positions=MAX_POSITIONS,
        depth=DEPTH,
        total=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        train=len(splits["train"]),
        validation=len(splits["validation"]),
        positions=positions,
    )
    if factor != 1:
        meta["branch_weight"] = factor
    if parent_tail:
        meta["parent_tail"] = sha256(parent_tail)
    if mix is not None:
        meta["grounding_mix"] = mix
    if copy_weight:
        meta["copy_attention_weight"] = copy_weight
    if best_only:
        meta["best_only"] = True
    if source.get("column_aliases"):
        meta["column_aliases"] = True
    if getattr(args, "tail_only", False):
        meta["tail_only"] = True
    if source.get("tool_prompt"):
        meta["tool_prompt"] = source["tool_prompt"]
    if init_adapter:
        tail = load_checkpoint(init_adapter)
        layers = adapter_layers(
            model, tail, meta["parent"], tok, meta.get("tool_prompt"), load_spans=spans
        )
        if tail["meta"]["depth"] != DEPTH:
            raise ValueError("Adapter depth must match the trainable blocks")
        # Copy into the private trainable parameters. Never train mmap tensors.
        layers.load_state_dict(tail["tail"])
        meta["init_adapter"] = sha256(init_adapter)
        del tail, layers
    if spans:
        if getattr(model, "span_copy", None) is None:
            model.span_copy = span_copy.SpanCopy(model.config.n_embd)
        else:
            model.span_copy.requires_grad_(True).train()
        extra = sum(p.numel() for p in model.span_copy.parameters())
        meta["span_copy"] = 1
        meta["total"] += extra
        meta["trainable"] += extra
    if stream and focus is not None:
        meta.update(whole_pass=True, validation_sample=len(splits["validation"]))
    elif stream:
        meta.update(
            chunk_steps=CHUNK_STEPS,
            validation_sample=min(VALIDATION_SIZE, len(splits["validation"])),
        )
    cache_size = 0 if stream else positions * model.config.n_embd * 4
    if memory_cache:
        # Cache is rebuilt deterministically on resume, not checkpointed.
        available = vm_bytes()
        if (
            available["Pages free"] + available["File-backed pages"]
            < 12 * GIB + cache_size
        ):
            raise MemoryError("Need 12 GiB of headroom plus the in-memory cache")
        meta["memory_cache"] = True
        cache_size = 0
    if args.resume:
        if json.loads((output / "run.json").read_text()) != meta:
            raise ValueError("Practice run inputs changed")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "run.json", meta)
    if shutil.disk_usage(output).free < 24 * GIB + cache_size:
        raise RuntimeError("Insufficient disk space for cache and snapshots")
    logging.info("Run: %s", meta)
    cache = None
    if not stream:
        cache = cache_features(
            model, rows, positions, None if memory_cache else output, guard
        )
    fit(model, rows, splits, cache, output, meta, guard, args.resume, focus)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "output", "parent", "tokenizer"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--serve-parent-port",
        type=int,
        help="Answer loopback chat requests with the immutable parent between batches",
    )
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument(
        "--init-adapter",
        type=Path,
        help="Start a new optimizer from a tail-only adapter for this parent and task",
    )
    weights.add_argument(
        "--parent-tail",
        type=Path,
        help="Use the latest practice blocks from the parent run",
    )
    parser.add_argument("--epochs", type=int, help="Cached passes; default 12")
    parser.add_argument(
        "--memory-cache",
        action="store_true",
        help="Keep frozen features in RAM if macOS has room; rebuild on resume",
    )
    parser.add_argument(
        "--branch-weight",
        type=float,
        default=1.0,
        help="Training-only multiplier for tokens where answers diverge (default 1)",
    )
    parser.add_argument(
        "--grounding-mix",
        type=float,
        help="Share of training loss for copy and operation targets; 0 for matched CE control",
    )
    parser.add_argument(
        "--span-copy",
        action="store_true",
        help="Learn to emit literal prompt spans in a grounding code adapter",
    )
    parser.add_argument(
        "--best-only",
        action="store_true",
        help="Keep the selected tail only; no optimizer snapshots or resume",
    )
    parser.add_argument(
        "--copy-attention-weight",
        type=float,
        default=0.0,
        help="Add this multiple of last-block copy attention NLL to grounding training",
    )
    parser.add_argument(
        "--tail-only",
        action="store_true",
        help="Keep best and latest tails instead of duplicating the frozen base",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="One pass with per-batch frozen features; grounding grids validate at the end",
    )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
