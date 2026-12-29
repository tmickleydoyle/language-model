#!/usr/bin/env python3
"""Train a language model on pre-tokenized text.

Reads the token files written by pretokenize_autocomplete.py and trains with
the Muon+AdamW optimizer. The model is the autocomplete preset by default
(384 wide, 6 heads, 8 layers, 512 context) or any rung of the scale ladder via
--scale.

Every TrainConfig field is a flag, for example:

  python scripts/train_autocomplete.py --scale 2M --max-steps 2000 --batch-size 8

A code model is trained the same way, on the token files of pretokenize_code.py
and without QK-norm, so that it can be exported to llama.cpp:

  python scripts/train_autocomplete.py --scale 20M --no-qk-norm --block-size 1024 \
      --tokenizer models/tokenizer_code --data-dir data/tokenized_code \
      --output-dir code_model

A model whose gradients do not fit in memory is updated a block at a time,
all of its blocks or a few of them with the others frozen:

  python scripts/train_autocomplete.py --scale 2B --no-qk-norm --block-size 1024 \
      --update-by-block --block-window 8 --batch-size 1 --grad-accum-steps 4

Run under torchrun to train on several GPUs:

  torchrun --nproc_per_node 4 scripts/train_autocomplete.py --scale 200M
"""

import argparse
import dataclasses
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.config import SCALE_LADDER, Config
from language_model.data import TokenDataset
from language_model.model.gpt import GPTLanguageModel
from language_model.tokenizer_hf import HFTokenizer
from language_model.training import TrainConfig, train
from language_model.training.lm_trainer import load_checkpoint
from scripts.paths import AUTOCOMPLETE_TOKENIZER

LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
logger = logging.getLogger(__name__)

TOKENIZER_PATH = AUTOCOMPLETE_TOKENIZER

# The defaults are the full-corpus run of the autocomplete preset: 94,500
# updates of 32,768 tokens (16 sequences of 512, accumulated 4 times) is 3.1B
# tokens, just under three passes over the 1.06B-token corpus that
# download_autocomplete_data.py builds. Short runs on small data want fewer
# steps and higher learning rates; the README has a recipe.
DEFAULTS = TrainConfig(
    data_dir=str(PROJECT_ROOT / "data" / "tokenized_autocomplete"),
    output_dir=str(PROJECT_ROOT / "autocomplete_model"),
    max_steps=94_500,
    batch_size=16,
    grad_accum_steps=4,
    muon_lr=2e-4,
    adamw_lr=3e-5,
    # A fraction of all steps: more than this spends too long at a reduced rate
    warmup_ratio=0.05,
    label_smoothing=0.05,
    eval_interval=2250,
    early_stop_patience=5,
    checkpoint_interval=500,
    log_interval=25,
)

# Completions logged during training, every second evaluation
SAMPLE_EVERY_EVALS = 2
SAMPLE_PROMPTS = 4
SAMPLE_PROMPT_TOKENS = 4


def sample_prompts(val_data: TokenDataset, tokenizer: HFTokenizer) -> list[list[int]]:
    """The opening tokens of a few validation texts, to complete during training."""
    tokens = np.asarray(val_data.tokens[:100_000])
    prompts: list[list[int]] = []
    for start in np.flatnonzero(tokens == tokenizer.BOS_TOKEN_ID):
        opening = tokens[start + 1 : start + 1 + SAMPLE_PROMPT_TOKENS].tolist()
        whole = len(opening) == SAMPLE_PROMPT_TOKENS
        if whole and not {tokenizer.BOS_TOKEN_ID, tokenizer.EOS_TOKEN_ID} & set(
            opening
        ):
            prompts.append([tokenizer.BOS_TOKEN_ID, *opening])
        if len(prompts) == SAMPLE_PROMPTS:
            break
    return prompts


def generate_samples(
    model: GPTLanguageModel,
    tokenizer: HFTokenizer,
    prompts: list[list[int]],
    max_new_tokens: int = 30,
) -> None:
    """Log a completion of each prompt, to watch the model improve."""
    device = next(model.parameters()).device
    was_training = model.training
    for prompt in prompts:
        input_ids = torch.tensor([prompt], dtype=torch.long, device=device)
        generated = model.generate(
            input_ids, max_new_tokens=max_new_tokens, temperature=0.3, top_k=10
        )[0].tolist()
        if tokenizer.EOS_TOKEN_ID in generated:
            generated = generated[: generated.index(tokenizer.EOS_TOKEN_ID)]

        # One line each, whatever the text contains
        shown = [
            " ".join(tokenizer.decode(ids, skip_special_tokens=True).split())
            for ids in (prompt, generated)
        ]
        logger.info(f'  Prompt: "{shown[0]}"')
        logger.info(f"  -> {shown[1]}")
    model.train(was_training)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a language model")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint to resume from (default: latest_checkpoint.pth in the "
        "output directory, when it matches the architecture)",
    )
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Start a new run from this checkpoint's weights (fresh optimizer and "
        "step counter), e.g. to continue a model on different data. Without "
        "--scale the model has the shape of the checkpoint's",
    )
    parser.add_argument(
        "--scale",
        choices=list(SCALE_LADDER),
        default=None,
        help="Train a rung of the scale ladder instead of the autocomplete preset",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=TOKENIZER_PATH,
        help="Tokenizer the data was encoded with",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "mps", "cpu"],
        default="auto",
        help="Where to train (auto: CUDA, then Apple MPS, then CPU)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Recompute block activations in backward: far less memory, slower steps",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="Context length in tokens (default: the model preset's)",
    )
    parser.add_argument(
        "--qk-norm",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Normalise queries and keys (default: on, or as the model that "
        "--init-from gives the shape has it). Without it the model is a Llama "
        "and export_llama.py can write it for llama.cpp",
    )
    for field in dataclasses.fields(TrainConfig):
        flag = "--" + field.name.replace("_", "-")
        default = getattr(DEFAULTS, field.name)
        if field.type is bool:
            parser.add_argument(
                flag, action=argparse.BooleanOptionalAction, default=default
            )
        else:
            parser.add_argument(flag, type=field.type, default=default)
    return parser.parse_args()


def build_model_config(
    scale: str | None,
    vocab_size: int,
    gradient_checkpointing: bool,
    device: str | None = None,
    block_size: int | None = None,
    qk_norm: bool | None = None,
    init_from: str | None = None,
) -> Config:
    """Model configuration for this run."""
    if scale is not None:
        config = Config.scale_preset(scale, device=device)
    elif init_from is not None:
        # The weights decide the shape: a published model has one of its own
        shape = load_checkpoint(init_from)["config"]
        config = Config.from_dict({**shape, "device": device})
    else:
        config = Config.autocomplete_preset(device=device)
    # The tokenizer decides the vocabulary, whatever the preset assumed.
    config.vocab_size = vocab_size
    config.gradient_checkpointing = gradient_checkpointing
    if qk_norm is not None:
        config.qk_norm = qk_norm
    if block_size is not None:
        config.block_size = block_size
    return config


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        **{f.name: getattr(args, f.name) for f in dataclasses.fields(TrainConfig)}
    )

    # Keep the log next to the checkpoints it describes. Under torchrun only
    # the first process writes it.
    if int(os.environ.get("RANK", "0")) == 0:
        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(Path(cfg.output_dir) / "training.log")
        file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logging.getLogger().addHandler(file_handler)

    logger.info("=" * 60)
    logger.info("Language Model Training")
    logger.info("=" * 60)

    if not args.tokenizer.exists():
        logger.error(f"Tokenizer not found at {args.tokenizer}")
        logger.error("Run train_autocomplete_tokenizer.py first.")
        sys.exit(1)
    if not (Path(cfg.data_dir) / "val.bin").exists():
        logger.error(f"Tokenized data not found at {cfg.data_dir}")
        logger.error("Run pretokenize_autocomplete.py first.")
        sys.exit(1)

    tokenizer = HFTokenizer(str(args.tokenizer))
    config = build_model_config(
        args.scale,
        tokenizer.vocab_size,
        args.gradient_checkpointing,
        args.device,
        args.block_size,
        args.qk_norm,
        args.init_from,
    )
    logger.info(f"Vocabulary size: {config.vocab_size}, device: {config.device}")

    val_data = TokenDataset(cfg.data_dir, "val", config.block_size)
    try:
        tokenizer.check_fingerprint(
            val_data.tokenizer_fingerprint, f"The data in {cfg.data_dir}"
        )
    except ValueError as error:
        logger.error(str(error))
        sys.exit(1)
    prompts = sample_prompts(val_data, tokenizer)

    def sample_after_eval(model: GPTLanguageModel, step: int, metrics: dict) -> None:
        # Code samples do not start with <bos>, so there is nothing to complete.
        if prompts and (step // cfg.eval_interval) % SAMPLE_EVERY_EVALS == 0:
            logger.info("Sample completions:")
            generate_samples(model, tokenizer, prompts)

    try:
        summary = train(
            config,
            cfg,
            resume=args.resume,
            on_eval=sample_after_eval,
            init_from=args.init_from,
        )
    except ValueError as error:
        # Data, tokenizer and checkpoint that do not belong together
        logger.error(str(error))
        sys.exit(1)

    logger.info("=" * 60)
    logger.info(f"Training finished at step {summary['steps']:,}")
    logger.info(
        f"Best validation loss: {summary['best_val_loss']:.4f} "
        f"(PPL {summary['best_val_ppl']:.2f})"
    )
    logger.info(f"Model saved to {cfg.output_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
