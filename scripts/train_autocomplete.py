#!/usr/bin/env python3
"""Train a causal LM for autocomplete on agentic coding prompts.

Trains on the pre-tokenized autocomplete data (see pretokenize_autocomplete.py)
with the Muon+AdamW optimizer. The model is the autocomplete preset by default
(384d, 6 heads, 8 layers, 512 context) or any rung of the scale ladder via
--scale. Designed for browser deployment via ONNX.

Every TrainConfig field can be overridden on the command line, for example:

  python scripts/train_autocomplete.py --max_steps 2000 --batch_size 8

Run under torchrun to train on several GPUs:

  torchrun --nproc_per_node 4 scripts/train_autocomplete.py --scale 200M
"""

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SCALE_LADDER, Config  # noqa: E402
from src.model.gpt import ModernGPTLanguageModel  # noqa: E402
from src.tokenizer_hf import HFTokenizer  # noqa: E402
from src.training import TrainConfig, train  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("autocomplete_training.log"),
    ],
)
logger = logging.getLogger(__name__)

# Must match pretokenize_autocomplete.py -- see the note there on 16k vs 24k.
TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_autocomplete_16k"

# One "epoch" of the previous epoch-based runs was 9000 batches of 16 with
# gradient accumulation 4, i.e. 2250 optimizer steps of 32,768 tokens.
STEPS_PER_EPOCH = 2250

# Defaults reproduce the token-packing run: 42 epochs = 94,500 steps = 3.0966B
# tokens over a 1.060B-token corpus (2.92 passes).
#
# LRs match the settings that trained the first 22M model; the 8e-5 / 1e-5 pair
# used for the first 52M attempt stalled.
#
# Batch 16 with accumulation 4 rather than batch 32 with accumulation 2: batch
# 32 needed 17.2GB of MPS allocation against 9.7GB for batch 16, for the same
# tokens per step.
#
# Warmup 0.05 not 0.10: it is a fraction of all steps, and 10% of 94,500 would
# spend 4.5 epochs at reduced LR.
DEFAULTS = TrainConfig(
    data_dir=str(PROJECT_ROOT / "data" / "tokenized_autocomplete"),
    output_dir=str(PROJECT_ROOT / "autocomplete_model"),
    max_steps=42 * STEPS_PER_EPOCH,
    batch_size=16,
    grad_accum_steps=4,
    muon_lr=2e-4,
    adamw_lr=3e-5,
    warmup_ratio=0.05,
    label_smoothing=0.05,
    eval_interval=STEPS_PER_EPOCH,
    early_stop_patience=5,
    # A crash should never cost more than about 20 minutes of compute.
    checkpoint_interval=500,
    log_interval=25,
)

SAMPLE_EVERY_EVALS = 2
SAMPLE_PROMPTS = [
    "Write a function that",
    "Refactor the",
    "Add unit tests for",
    "Fix the bug where",
]


def generate_samples(
    model: ModernGPTLanguageModel,
    tokenizer: HFTokenizer,
    prompts: list[str],
    max_new_tokens: int = 30,
) -> None:
    """Generate sample completions for monitoring training progress."""
    device = next(model.parameters()).device
    was_training = model.training
    for prompt_text in prompts:
        input_ids = torch.tensor(
            [[tokenizer.BOS_TOKEN_ID] + tokenizer.encode(prompt_text)],
            dtype=torch.long,
            device=device,
        )
        generated = model.generate(
            input_ids, max_new_tokens=max_new_tokens, temperature=0.3, top_k=10
        )[0].tolist()
        if tokenizer.EOS_TOKEN_ID in generated:
            generated = generated[: generated.index(tokenizer.EOS_TOKEN_ID)]

        decoded = tokenizer.decode(generated, skip_special_tokens=True)
        logger.info(f'  Prompt: "{prompt_text}"')
        logger.info(f"  -> {decoded}")
    model.train(was_training)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train autocomplete model")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint to resume from (default: latest_checkpoint.pth in the "
        "output directory, when it matches the architecture)",
    )
    parser.add_argument(
        "--init_from",
        type=str,
        default=None,
        help="Start a new run from this checkpoint's weights (fresh optimizer and "
        "step counter), e.g. to continue a model on different data",
    )
    parser.add_argument(
        "--scale",
        choices=list(SCALE_LADDER),
        default=None,
        help="Train a rung of the scale ladder instead of the autocomplete preset",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Recompute block activations in backward: far less memory, slower steps",
    )
    for field in dataclasses.fields(TrainConfig):
        default = getattr(DEFAULTS, field.name)
        if field.type is bool:
            parser.add_argument(
                f"--{field.name}",
                action=argparse.BooleanOptionalAction,
                default=default,
            )
        else:
            parser.add_argument(f"--{field.name}", type=field.type, default=default)
    return parser.parse_args()


def build_model_config(
    scale: str | None, vocab_size: int, gradient_checkpointing: bool
) -> Config:
    """Model configuration for this run."""
    if scale is not None:
        config = Config.scale_preset(scale)
    else:
        config = Config.autocomplete_preset()
        # No dropout. The preset's 0.15 was tuned for "~300-500K prompts"; this
        # corpus is 7.4M prompts / 1.06B tokens at under 3 passes, where there
        # is nothing to regularize against. On an earlier run the same model on
        # the same batches scored 2.6717 with dropout on and 3.6840 with it off:
        # it had adapted to the 1/(1-p) scaling and was badly underconfident in
        # eval mode, which is the only mode generation and deployment use.
        config.dropout = 0.0
    # The tokenizer decides the vocabulary, whatever the preset assumed.
    config.vocab_size = vocab_size
    config.gradient_checkpointing = gradient_checkpointing
    return config


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        **{f.name: getattr(args, f.name) for f in dataclasses.fields(TrainConfig)}
    )

    logger.info("=" * 60)
    logger.info("Autocomplete Model Training")
    logger.info("=" * 60)

    if not TOKENIZER_PATH.exists():
        logger.error(f"Tokenizer not found at {TOKENIZER_PATH}")
        logger.error("Run train_autocomplete_tokenizer.py first.")
        sys.exit(1)
    if not (Path(cfg.data_dir) / "train.bin").exists():
        logger.error(f"Tokenized data not found at {cfg.data_dir}")
        logger.error("Run pretokenize_autocomplete.py first.")
        sys.exit(1)

    tokenizer = HFTokenizer(str(TOKENIZER_PATH))
    config = build_model_config(
        args.scale, tokenizer.vocab_size, args.gradient_checkpointing
    )
    logger.info(f"Vocabulary size: {config.vocab_size}, device: {config.device}")

    def sample_after_eval(
        model: ModernGPTLanguageModel, step: int, metrics: dict
    ) -> None:
        if (step // cfg.eval_interval) % SAMPLE_EVERY_EVALS == 0:
            logger.info("Sample completions:")
            generate_samples(model, tokenizer, SAMPLE_PROMPTS)

    summary = train(
        config,
        cfg,
        resume=args.resume,
        on_eval=sample_after_eval,
        init_from=args.init_from,
    )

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
