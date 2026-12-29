#!/usr/bin/env python3
"""Start or resume the 1.99B Python model. No pretrained weights."""

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.config import Config
from language_model.data.token_dataset import TokenDataset
from language_model.tokenizer_hf import HFTokenizer
from language_model.training.lm_trainer import TrainConfig, estimate_memory, train
from scripts.complete_python import generation_inputs, probe_batch
from scripts.prepare_python import CONTEXT

GIB = 1024**3


def vm_bytes():
    raw = subprocess.check_output(["vm_stat"], text=True)
    page_size = int(raw.split("page size of ")[1].split()[0])
    counters = {}
    for line in raw.splitlines()[1:]:
        name, sep, n = line.partition(":")
        if sep and n.strip().rstrip(".").isdigit():
            counters[name] = int(n.strip().rstrip(".")) * page_size
    return counters


def shape(vocab_size):
    config = Config.scale_preset("2B", device="cpu")
    config.vocab_size = vocab_size
    config.ffn_dim = 6912
    config.block_size = CONTEXT
    config.qk_norm = False
    return config


def checkpoint_questions(path, output, config, tokenizer):
    """Capture blind completions only. No target answers, execution or sampling."""
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    questions = json.loads(content)
    inputs = [generation_inputs(config, tokenizer, q["request"]) for q in questions]
    if not inputs or sum(len(ids) + limit for ids, _, limit in inputs) > 4096:
        raise ValueError(
            "Supply a nonempty quiz of at most 4096 total prompt + completion tokens"
        )

    def capture(model, step, metrics):
        was_training = model.training
        try:
            model.eval()
            replies = probe_batch(model, tokenizer, inputs)
        finally:
            model.train(was_training)
        answers = [
            dict(q, **reply) for q, reply in zip(questions, replies, strict=True)
        ]
        report = {
            "step": step,
            "question_sha256": digest,
            "answers": answers,
            "tokenizer": tokenizer.fingerprint,
        }
        dest = output / f"answers-{step}.json"
        pending = dest.with_suffix(".tmp")
        pending.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        pending.replace(dest)
        logging.info("Saved %d blind answers to %s", len(answers), dest)

    return capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--questions",
        type=Path,
        help="Fixed JSON question list; save answers at evaluation steps without running generated code",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=2000)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--resume", action="store_true")
    start.add_argument(
        "--init-from",
        type=Path,
        help="Start a new data phase from this Python checkpoint with fresh optimizer state",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    # A queued job can be cancelled before it starts without signalling a
    # running trainer or modifying its checkpoint or data files.
    if (args.output_dir / "CANCELLED").exists():
        parser.error(f"Launch cancelled in {args.output_dir}; use a fresh directory")
    target = args.output_dir / "latest_checkpoint.pth"
    if args.resume and not target.exists():
        parser.error("Missing latest checkpoint")
    if not args.resume and any(args.output_dir.glob("*.pth")):
        parser.error("Use a fresh directory or --resume")
    if args.max_steps <= 1 or args.threads <= 0:
        parser.error("Need at least two steps and one CPU thread")
    torch.set_num_threads(args.threads)
    tokenizer = HFTokenizer(str(args.tokenizer))
    for split in ("train", "val"):
        data = TokenDataset(args.data_dir, split, CONTEXT)
        tokenizer.check_fingerprint(data.tokenizer_fingerprint, split)
    config = shape(tokenizer.vocab_size)
    cfg = TrainConfig(
        data_dir=str(args.data_dir),
        output_dir=str(args.output_dir),
        max_steps=args.max_steps,
        batch_size=1,
        grad_accum_steps=1,
        update_by_block=True,
        block_window=2,
        block_window_updates=8,
        muon_lr=3e-4,
        adamw_lr=1.5e-4,
        warmup_ratio=min(0.1, 64 / args.max_steps),
        log_interval=1,
        checkpoint_interval=32,
        eval_interval=64,
        eval_batches=6,
        early_stop_patience=0,
        prompt_format="single-file-python",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output_dir).free < 36 * GIB:
        parser.error("Need 36 GiB free for checkpoints")
    if sys.platform == "darwin":
        stats = vm_bytes()
        budget = stats["Pages free"] + stats["File-backed pages"]
        need = estimate_memory(config, cfg)
        logging.info(
            "Estimate %.2f GiB, free plus file-backed %.2f GiB",
            need / GIB,
            budget / GIB,
        )
        if budget < need + GIB:
            parser.error("Close other workloads before training")

        # Interrupt only this run if macOS starts paging heavily.
        def watchdog():
            import _thread
            import time

            while True:
                time.sleep(5)
                if vm_bytes()["Swapouts"] - stats["Swapouts"] > 256 * 1024**2:
                    logging.error(
                        "System swapped out more than 256 MiB; interrupting this run"
                    )
                    _thread.interrupt_main()
                    return

        threading.Thread(target=watchdog, daemon=True).start()
    train(
        config,
        cfg,
        resume=str(target) if args.resume else None,
        init_from=str(args.init_from) if args.init_from else None,
        on_eval=checkpoint_questions(args.questions, args.output_dir, config, tokenizer)
        if args.questions
        else None,
    )


if __name__ == "__main__":
    main()
