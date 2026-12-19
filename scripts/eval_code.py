#!/usr/bin/env python3
"""Measure what a code model can do: write files, fill in the middle, edit.

Held-out records are turned into the three kinds of sample the model was
trained on. For each kind the script reports

- the loss on the part the model has to write (every token of a file, the
  missing piece, the answer to an edit request). This is the number to compare
  between two models or two ways of preparing the data.
- for fill-in-the-middle and edits, how often what the model writes by itself
  is exactly right: the rest of a line, and search/replace blocks that turn
  the old file into the new one.
- whether its confidence means anything. A completion is only worth showing
  where the model is sure, so each one is cut before the first token it gives
  less than 50%: how often is something left to show, and how often is what is
  left right? The calibration error is the gap between how sure the model
  says it is of the next token and how often it is right (0 is perfect).

Usage:
  python scripts/eval_code.py
  python scripts/eval_code.py --model-dir code_model --samples 500 --json metrics.json
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.data.code_samples import (
    apply_edit_blocks,
    edit_blocks,
    edit_prompt,
    files_sample,
    format_edit_blocks,
    infill_prompt,
    parse_edit_blocks,
    split_at_cursor,
)
from language_model.model.gpt import IGNORE_INDEX, GPTLanguageModel
from language_model.tokenizer_hf import HFTokenizer
from scripts.paths import CODE_DATA, CODE_MODEL, CODE_TOKENIZER
from scripts.serve_autocomplete import Completer

logger = logging.getLogger(__name__)

# Cuts tried per file to find a missing piece that is the rest of one line
CURSOR_TRIES = 8
# Tokens the model may write beyond the length of the right answer
SLACK_TOKENS = 16
# A completion is shown up to the first token the model gives less than this
MIN_CONFIDENCE = 0.5
CALIBRATION_BINS = 10

# One thing to score: the prompt, the tokens that should follow it, and, for
# edits, the file before and after.
Case = Tuple[List[int], List[int], Optional[Tuple[str, str]]]


def read_records(path: Path, limit: int) -> List[Dict[str, Any]]:
    """The first ``limit`` records of a corpus file."""
    records = []
    with open(path, "r", encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                records.append(json.loads(line))
            if len(records) == limit:
                break
    return records


def file_cases(
    tokenizer: HFTokenizer, records: List[Dict[str, Any]], block_size: int
) -> Iterator[Case]:
    """Whole files: every token after the first is scored."""
    for record in records:
        ids = files_sample(
            tokenizer, [(record.get("path"), record["text"])], record.get("repo")
        )
        yield ids[:1], ids[1 : block_size + 1], None


def infill_cases(
    tokenizer: HFTokenizer,
    records: List[Dict[str, Any]],
    block_size: int,
    rng: random.Random,
) -> Iterator[Case]:
    """The rest of one line, given what is before and after it."""
    for record in records:
        for _ in range(CURSOR_TRIES):
            prefix, middle, suffix = split_at_cursor(record["text"], rng)
            if middle and "\n" not in middle:
                break
        else:
            continue
        answer = [*tokenizer.encode_literal(middle), tokenizer.EOS_TOKEN_ID]
        prompt = infill_prompt(
            tokenizer,
            prefix,
            suffix,
            record.get("path"),
            record.get("repo"),
            max_tokens=block_size - len(answer) - SLACK_TOKENS,
        )
        yield prompt, answer, None


def edit_cases(
    tokenizer: HFTokenizer, records: List[Dict[str, Any]], block_size: int
) -> Iterator[Case]:
    """The blocks of a commit, given its message and the file before it."""
    turn_end = tokenizer.special_id("<|im_end|>")
    for record in records:
        if "old" not in record:
            continue
        blocks = edit_blocks(record["old"], record["text"])
        if blocks is None:
            continue
        path = record.get("path") or "file"
        prompt = edit_prompt(tokenizer, record["message"], path, record["old"])
        answer = [*tokenizer.encode_literal(format_edit_blocks(path, blocks)), turn_end]
        if len(prompt) + len(answer) + SLACK_TOKENS <= block_size:
            yield prompt, answer, (record["old"], record["text"])


class Confidence:
    """Records how sure the model is of each token it writes.

    Used as the model's logits processor; changes nothing.
    """

    def __init__(self) -> None:
        self.probabilities: List[float] = []

    def __call__(self, idx: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        self.probabilities.append(F.softmax(logits[0], dim=-1).max().item())
        return logits


def write(
    model: GPTLanguageModel, prompt: List[int], max_new_tokens: int, stop: int
) -> Tuple[List[int], List[float]]:
    """The model's most likely continuation of ``prompt``, up to the ``stop`` token.

    Returns the tokens and the probability the model gave each of them.
    """
    device = next(model.parameters()).device
    confidence = Confidence()
    written = model.generate(
        torch.tensor([prompt], dtype=torch.long, device=device),
        max_new_tokens=max_new_tokens,
        top_k=1,
        logits_processor=confidence,
        eos_token_id=stop,
    )[0, len(prompt) :].tolist()
    if stop in written:
        written = written[: written.index(stop)]
    return written, confidence.probabilities[: len(written)]


def confident_part(
    tokens: List[int], probabilities: List[float], min_confidence: float
) -> List[int]:
    """The tokens before the first one the model gave less than ``min_confidence``."""
    for position, probability in enumerate(probabilities):
        if probability < min_confidence:
            return tokens[:position]
    return tokens


@torch.inference_mode()
def score(
    model: GPTLanguageModel, tokenizer: HFTokenizer, cases: List[Case], generate: bool
) -> Dict[str, Any]:
    """Loss and calibration on the expected tokens and, with ``generate``, how often the model's own output is right."""
    device = next(model.parameters()).device
    loss_sum, tokens, exact, shown, shown_right = 0.0, 0, 0, 0, 0
    # Per bin of confidence: tokens, summed confidence, tokens predicted right
    bins = torch.zeros(CALIBRATION_BINS, 3)
    examples: List[Dict[str, str]] = []

    for prompt, answer, change in cases:
        ids = torch.tensor([prompt + answer], dtype=torch.long, device=device)
        targets = ids[:, 1:].clone()
        targets[:, : len(prompt) - 1] = IGNORE_INDEX
        logits, loss = model(ids[:, :-1], targets)
        loss_sum += loss.item() * len(answer)
        tokens += len(answer)

        probability, predicted = F.softmax(
            logits[0, len(prompt) - 1 :].float(), -1
        ).max(-1)
        right = (predicted == targets[0, len(prompt) - 1 :]).float()
        which = (probability * CALIBRATION_BINS).long().clamp(max=CALIBRATION_BINS - 1)
        counts = torch.stack([torch.ones_like(right), probability, right], dim=1)
        bins.index_add_(0, which.cpu(), counts.cpu())
        if not generate:
            continue

        written, probabilities = write(
            model, prompt, len(answer) + SLACK_TOKENS, answer[-1]
        )
        text, expected = tokenizer.decode(written), tokenizer.decode(answer[:-1])
        if change is None:
            exact += text == expected
        else:
            exact += apply_edit_blocks(change[0], parse_edit_blocks(text)) == change[1]
        sure = tokenizer.decode(confident_part(written, probabilities, MIN_CONFIDENCE))
        shown += bool(sure)
        shown_right += bool(sure) and expected.startswith(sure)
        examples.append({"expected": expected, "written": text, "shown": sure})

    result: Dict[str, Any] = {
        "cases": len(cases),
        "tokens": tokens,
        "loss": loss_sum / max(tokens, 1),
        "next_token_right": (bins[:, 2].sum() / max(tokens, 1)).item(),
        # Expected calibration error: the gap between confidence and accuracy
        # in each bin, weighted by how many tokens fall in it
        "calibration_error": (
            (bins[:, 1] - bins[:, 2]).abs().sum() / max(tokens, 1)
        ).item(),
    }
    if generate:
        result["exact"] = exact / max(len(cases), 1)
        result["shown"] = shown / max(len(cases), 1)
        result["shown_right"] = shown_right / max(shown, 1)
        result["examples"] = examples
    return result


def evaluate_code(
    model: GPTLanguageModel,
    tokenizer: HFTokenizer,
    records: List[Dict[str, Any]],
    generate: bool = True,
    seed: int = 0,
) -> Dict[str, Dict[str, Any]]:
    """Score a model on files, fill-in-the-middle and edits built from ``records``."""
    block_size = model.config.block_size
    was_training = model.training
    model.eval()
    results = {
        "files": score(
            model, tokenizer, list(file_cases(tokenizer, records, block_size)), False
        ),
        "infill": score(
            model,
            tokenizer,
            list(infill_cases(tokenizer, records, block_size, random.Random(seed))),
            generate,
        ),
        "edit": score(
            model, tokenizer, list(edit_cases(tokenizer, records, block_size)), generate
        ),
    }
    model.train(was_training)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a code model")
    parser.add_argument("--model-dir", type=Path, default=CODE_MODEL)
    parser.add_argument("--data-dir", type=Path, default=CODE_DATA)
    parser.add_argument("--tokenizer", type=Path, default=CODE_TOKENIZER)
    parser.add_argument(
        "--samples", type=int, default=200, help="Held-out records to read"
    )
    parser.add_argument(
        "--examples", type=int, default=3, help="Outputs to print per kind"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--json", type=Path, default=None, help="Write the numbers here"
    )
    args = parser.parse_args()

    checkpoint = args.model_dir / "best_model.pth"
    val_file = args.data_dir / "val.jsonl"
    for path in (checkpoint, val_file):
        if not path.exists():
            logger.error(f"Not found: {path}")
            sys.exit(1)

    completer = Completer.load(checkpoint, args.tokenizer, args.device)
    records = read_records(val_file, args.samples)
    results = evaluate_code(completer.model, completer.tokenizer, records)

    logger.info(f"{checkpoint} ({completer.info['parameters']:,} parameters)")
    logger.info(
        f"{'kind':8} {'cases':>6} {'tokens':>8} {'loss':>7} {'calibration':>12} "
        f"{'exact':>7} {'shown':>7} {'right':>7}"
    )
    for kind, result in results.items():
        written = [
            f"{result[name]:.1%}" if name in result else "-"
            for name in ("exact", "shown", "shown_right")
        ]
        logger.info(
            f"{kind:8} {result['cases']:6d} {result['tokens']:8d} {result['loss']:7.3f} "
            f"{result['calibration_error']:12.3f} "
            + " ".join(f"{value:>7}" for value in written)
        )
        for example in result.pop("examples", [])[: args.examples]:
            logger.info(f"    expected: {example['expected']!r:.100}")
            logger.info(f"    written:  {example['written']!r:.100}")
            logger.info(f"    shown:    {example['shown']!r:.100}")

    if args.json is not None:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
