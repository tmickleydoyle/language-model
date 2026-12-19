#!/usr/bin/env python3
"""Try a code model on a file: fill in at a cursor, or ask for a change.

  # What belongs at line 12, column 8 of src/app.ts?
  python scripts/complete_code.py infill src/app.ts --line 12 --column 8

  # Read the whole file and answer with search/replace blocks
  python scripts/complete_code.py edit src/app.ts --request "Rename load to fetchItem"

Both use the prompts the model was trained on (language_model/data/code_samples.py).
infill prints only what the model is sure of: the completion stops before the
first token it gives less than --min-confidence (0 shows everything).
With --apply, edit writes the changed file back when every block matches.
"""

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.data.code_samples import (
    NO_CHANGES,
    apply_edit_blocks,
    edit_prompt,
    infill_prompt,
    parse_edit_blocks,
)
from scripts.eval_code import MIN_CONFIDENCE, confident_part, write
from scripts.paths import CODE_MODEL, CODE_TOKENIZER
from scripts.serve_autocomplete import Completer

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT = CODE_MODEL / "best_model.pth"


def generate(
    completer: Completer,
    prompt: list,
    max_new_tokens: int,
    stop: int,
    min_confidence: float = 0.0,
) -> str:
    """The model's most likely continuation of ``prompt``, as far as it is sure of it."""
    written, probabilities = write(completer.model, prompt, max_new_tokens, stop)
    return completer.tokenizer.decode(
        confident_part(written, probabilities, min_confidence)
    )


def infill(completer: Completer, args: argparse.Namespace) -> None:
    """Print what the model would write at a cursor."""
    text = args.file.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    if not 1 <= args.line <= len(lines):
        raise ValueError(f"{args.file} has {len(lines)} lines, no line {args.line}")
    line = lines[args.line - 1].rstrip("\r\n")
    column = len(line) if args.column is None else min(args.column, len(line))
    cursor = sum(len(earlier) for earlier in lines[: args.line - 1]) + column

    tokenizer = completer.tokenizer
    prompt = infill_prompt(
        tokenizer,
        text[:cursor],
        text[cursor:],
        args.file.name,
        max_tokens=completer.model.config.block_size - args.max_new_tokens,
    )
    print(
        generate(
            completer,
            prompt,
            args.max_new_tokens,
            tokenizer.EOS_TOKEN_ID,
            args.min_confidence,
        )
    )


def edit(completer: Completer, args: argparse.Namespace) -> None:
    """Print the model's answer to a change request, and apply it if asked to."""
    text = args.file.read_text(encoding="utf-8")
    tokenizer = completer.tokenizer
    prompt = edit_prompt(tokenizer, args.request, args.file.name, text)
    room = completer.model.config.block_size - len(prompt)
    if room < 1:
        raise ValueError(
            f"{args.file} and the request are {len(prompt)} tokens, more than the "
            f"model's context of {completer.model.config.block_size}"
        )

    answer = generate(
        completer,
        prompt,
        min(args.max_new_tokens, room),
        tokenizer.special_id("<|im_end|>"),
    )
    print(answer)
    if answer.strip() == NO_CHANGES:
        return
    blocks = parse_edit_blocks(answer)
    changed = apply_edit_blocks(text, blocks) if blocks else None
    if changed is None:
        logger.info("The answer has no blocks that each match the file exactly once.")
    elif args.apply:
        args.file.write_text(changed, encoding="utf-8")
        logger.info(f"Changed {args.file}")
    else:
        logger.info("Every block matches the file. Pass --apply to change it.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Try a code model on a file")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", type=Path, default=CODE_TOKENIZER)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    commands = parser.add_subparsers(dest="command", required=True)

    infill_parser = commands.add_parser("infill", help="Fill in at a cursor")
    infill_parser.add_argument("file", type=Path)
    infill_parser.add_argument("--line", type=int, required=True, help="1 is the first")
    infill_parser.add_argument(
        "--column",
        type=int,
        default=None,
        help="Characters before the cursor on that line (default: its end)",
    )
    infill_parser.add_argument(
        "--min-confidence",
        type=float,
        default=MIN_CONFIDENCE,
        help="Stop before the first token the model gives less than this",
    )

    edit_parser = commands.add_parser("edit", help="Ask for a change to the file")
    edit_parser.add_argument("file", type=Path)
    edit_parser.add_argument("--request", required=True, help="What to change")
    edit_parser.add_argument(
        "--apply", action="store_true", help="Write the changed file back"
    )
    args = parser.parse_args()

    for path in (args.checkpoint, args.file):
        if not path.exists():
            logger.error(f"Not found: {path}")
            sys.exit(1)
    try:
        completer = Completer.load(args.checkpoint, args.tokenizer, args.device)
        (infill if args.command == "infill" else edit)(completer, args)
    except ValueError as error:
        logger.error(str(error))
        sys.exit(1)


if __name__ == "__main__":
    main()
