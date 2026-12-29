#!/usr/bin/env python3
"""Measure two sets of verified targets against one frozen Python checkpoint.

Run once per arm in a separate process. The model is evaluated end to end;
only the last block and final norm are fitted. Saved tails need their parent.
"""

import argparse
import hashlib
import json
import logging
import random
import sys
import time
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.config import Config
from language_model.data.token_dataset import TokenDataset
from language_model.model.gpt import IGNORE_INDEX
from language_model.tokenizer_hf import HFTokenizer
from language_model.training.lm_trainer import (
    TrainConfig,
    evaluate,
    load_checkpoint,
    save_checkpoint,
)
from scripts.complete_python import (
    apply_practice_tail,
    bind_columns,
    generation_inputs,
    mapped_model,
    probe_batch,
    rename_columns,
    request_ids,
)
from scripts.distill_analyst import END, LIMIT, SEED, answers, write_json
from scripts.download_python_data import sha256
from scripts.train_python import GIB, vm_bytes

ARMS = ("control", "teacher")
BATCH_SIZE = 6
EPOCHS = 4
LR = 3e-5


def load_pairs(work):
    rows = json.loads((work / "selection.json").read_text())["rows"]
    teacher = answers(work, rows)
    selected = {r["id"]: dict(r, teacher=teacher[r["id"]]) for r in rows}
    pairs = json.loads((work / "pairs.json").read_text())
    if not 0 < len(pairs) <= LIMIT or len({r["id"] for r in pairs}) != len(pairs):
        raise ValueError("Need distinct verified pairs")
    for pair in pairs:
        if pair.get("cases", 0) < 4 or {
            k: v for k, v in pair.items() if k != "cases"
        } != selected.get(pair["id"]):
            raise ValueError("Pair does not match reviewed data")
    return pairs


def examples(tokenizer, pairs, arm, context):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    result = []
    for row in pairs:
        comment = "# " + row["prompt"] + "\n"
        head = row["header"]
        requests = [
            dict(mode="prompt", prompt=row["prompt"]),
            dict(mode="prefix", prefix=comment + head),
            dict(mode="infill", prefix=comment + head, suffix=END),
        ]
        for req in requests:
            mode = req["mode"]
            prompt, stop = request_ids(tokenizer, req, context)
            answer = row[arm]
            if mode != "infill":
                answer += END
            if mode == "prompt":
                answer = head + answer
            ids = tokenizer.encode_literal(answer) + [stop]
            if mode == "prompt":
                ids.append(tokenizer.EOS_TOKEN_ID)
            if not prompt or len(prompt) + len(ids) > context:
                raise ValueError("Training example exceeds context")
            # The first answer token is predicted from the last input token.
            result.append((prompt + ids[:-1], [IGNORE_INDEX] * (len(prompt) - 1) + ids))
    return result


def paired_batch(tokenizer, pairs, arm, context):
    encoded = {name: examples(tokenizer, pairs, name, context) for name in ARMS}
    width = max(len(x) for rows in encoded.values() for x, _ in rows)
    # Shared right padding balances transformer compute. It cannot influence
    # earlier causal positions and never contributes to the response loss.
    x = torch.full((len(encoded[arm]), width), tokenizer.EOS_TOKEN_ID, dtype=torch.long)
    labels = torch.full_like(x, IGNORE_INDEX)
    for i, (ids, target) in enumerate(encoded[arm]):
        x[i, : len(ids)] = torch.tensor(ids)
        labels[i, : len(ids)] = torch.tensor(target)
    return x, labels


def load_parent(path, tok, *, depth=1, tail_path=None, on_parent=None):
    state = load_checkpoint(path)
    tok.check_fingerprint(state.get("tokenizer"), str(path))
    config = Config.from_dict({**state["config"], "device": "cpu"})
    if config.dropout or config.use_moe or state.get("imported_from"):
        raise ValueError("Expected a dense, dropout-free scratch checkpoint")
    if not 1 <= depth <= config.n_layer:
        raise ValueError("Invalid number of trainable blocks")
    model = mapped_model(config, state)
    step = state["step"]
    if tail_path is not None:
        tail = load_checkpoint(tail_path)
        apply_practice_tail(model, state, tail)
        step = tail["step"]
    if on_parent is not None:
        on_parent(model, tok, depth)
    # Never update memory mapped parameters in place, even on private mappings.
    for index in range(-depth, 0):
        model.blocks[index] = deepcopy(model.blocks[index]).requires_grad_(True)
    model.norm = deepcopy(model.norm).requires_grad_(True)
    return model, step


@torch.no_grad()
def features(model, ids, *, depth=1):
    result = model.token_embedding(ids)
    for layer in model.blocks[:-depth]:
        result = layer(result)[0]
    return result


def response_loss(model, x, labels):
    hidden = model.blocks[-1](x)[0]
    logits = model.lm_head(model.norm(hidden))
    losses = F.cross_entropy(
        logits.transpose(1, 2), labels, ignore_index=IGNORE_INDEX, reduction="none"
    )
    # Give each problem equal weight, not each token of a verbose solution.
    return (losses.sum(1) / (labels != IGNORE_INDEX).sum(1)).mean()


@torch.no_grad()
def capture(model, tok, quiz, destination, step):
    questions = json.loads(quiz.read_text())
    replies = []
    batch = []
    budget = 0
    columns = []
    for question in questions:
        request = question["request"]
        mapping = {}
        if getattr(model, "column_aliases", False):
            request, mapping = bind_columns(request)
        columns.append(mapping)
        ids, stop, cap = generation_inputs(model.config, tok, request)
        if budget + len(ids) + cap > 4096:
            replies.extend(probe_batch(model, tok, batch))
            batch = []
            budget = 0
        batch.append((ids, stop, cap))
        budget += len(ids) + cap
    if not batch:
        raise ValueError("Empty benchmark")
    replies.extend(probe_batch(model, tok, batch))
    for reply, mapping in zip(replies, columns, strict=True):
        reply["code"] = rename_columns(reply["code"], mapping)
    result = [dict(q, **a) for q, a in zip(questions, replies, strict=True)]
    write_json(
        destination / f"answers-{step}.json",
        dict(
            step=step,
            question_sha256=sha256(quiz),
            tokenizer=tok.fingerprint,
            answers=result,
        ),
    )
    logging.info(
        "Captured %d predictions for %s at step %d", len(result), destination.name, step
    )


def run(args):
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    rng = random.Random(SEED)
    work = args.work
    plan = json.loads((work / "plan.json").read_text())
    if (
        sha256(args.parent) != plan["parent_sha256"]
        or sha256(work / "selection.json") != plan["selection"]
    ):
        raise ValueError("Experiment inputs changed")
    quizzes = {
        "deepseek": args.questions,
        "business": args.challenge,
        "near": work / "near/questions.json",
    }
    if {key: sha256(path) for key, path in quizzes.items()} != plan["quiz_hashes"]:
        raise ValueError("Frozen questions changed")
    pairs = load_pairs(work)
    if sha256(work / "pairs.json") != plan["pairs"]:
        raise ValueError("Verified pairs changed")
    tok = HFTokenizer(str(args.tokenizer))
    if sys.platform == "darwin":
        initial = vm_bytes()
        if initial["Pages free"] + initial["File-backed pages"] < 12 * GIB:
            raise RuntimeError("Need 12 GiB of headroom before loading 2B weights")

    # teacher/ holds the immutable, raw API replies, not model artifacts.
    output = work / ("distilled" if args.arm == "teacher" else "control")
    output.mkdir(exist_ok=False)
    for name in quizzes:
        (output / name).mkdir()

    def guard():
        if (work / "STOP").exists():
            raise InterruptedError("Stopped between batches")
        if (
            sys.platform == "darwin"
            and vm_bytes()["Swapouts"] - initial["Swapouts"] > 128 * 1024**2
        ):
            raise MemoryError("Swap increased by more than 128 MiB")

    guard()
    model, parent_step = load_parent(args.parent, tok)
    config = model.config
    validation = TokenDataset(args.validation, "val", config.block_size)
    tok.check_fingerprint(validation.tokenizer_fingerprint, str(args.validation))
    cfg = TrainConfig(
        data_dir=str(args.validation),
        output_dir=str(output),
        batch_size=1,
        eval_batches=6,
    )
    x, y = paired_batch(tok, pairs, args.arm, config.block_size)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, foreach=False)
    meta = dict(
        parent=plan["parent_sha256"],
        parent_step=parent_step,
        arm=args.arm,
        seed=SEED,
        trainable=sum(p.numel() for p in params),
        total=sum(p.numel() for p in model.parameters()),
        pairs=plan["pairs"],
        tokenizer=tok.fingerprint,
        learning_rate=LR,
        epochs=EPOCHS,
        examples=len(x),
        positions_per_epoch=x.numel(),
        targets_per_epoch=int((y != IGNORE_INDEX).sum()),
        validation=validation.completion_fingerprint(),
    )
    write_json(output / "run.json", meta)
    logging.info("Run: %s", meta)
    measurements = []
    step = 0

    def measure(epoch):
        guard()
        loss = evaluate(model, validation, cfg, torch.device("cpu"), None)["loss"]
        logging.info("Epoch %d: validation %.5f", epoch, loss)
        for name, path in quizzes.items():
            guard()
            capture(model, tok, path, output / name, step)
        return loss

    if args.arm == "control":
        write_json(output / "baseline.json", dict(validation=measure(0)))
    start = time.monotonic()
    cache = []
    for batch in x.split(BATCH_SIZE):
        guard()
        cache.append(features(model, batch))
    cached = torch.cat(cache)
    del cache
    preprocessing = time.monotonic() - start
    logging.info("Cached frozen states in %.1f s", preprocessing)
    for epoch in range(1, EPOCHS + 1):
        order = list(range(len(y)))
        rng.shuffle(order)
        losses = []
        start = time.monotonic()
        for offset in range(0, len(order), BATCH_SIZE):
            guard()
            idx = order[offset : offset + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            loss = response_loss(model, cached[idx], y[idx])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
            step += 1
        info = dict(
            epoch=epoch,
            step=step,
            seconds=time.monotonic() - start,
            loss=sum(losses) / len(losses),
            order_sha256=hashlib.sha256(json.dumps(order).encode()).hexdigest(),
        )
        logging.info("Epoch: %s", info)
        if epoch in (1, EPOCHS):
            optimizer.zero_grad(set_to_none=True)
            save_checkpoint(
                output / f"tail-{step}.pth",
                dict(
                    meta=meta,
                    step=step,
                    block=model.blocks[-1].state_dict(),
                    norm=model.norm.state_dict(),
                ),
            )
            info["validation"] = measure(epoch)
        measurements.append(info)
    write_json(
        output / "metrics.json",
        dict(precompute_seconds=preprocessing, epochs=measurements),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    for field in (
        "work",
        "tokenizer",
        "parent",
        "validation",
        "questions",
        "challenge",
    ):
        parser.add_argument("--" + field, required=True, type=Path)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
