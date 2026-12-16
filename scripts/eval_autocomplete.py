#!/usr/bin/env python3
"""Evaluate the autocomplete model on perplexity and completion quality.

Loads the best checkpoint, computes validation perplexity, and generates
sample completions with agentic coding prompts for qualitative inspection.

Usage:
  python scripts/eval_autocomplete.py
  python scripts/eval_autocomplete.py --model-dir autocomplete_model_small \
      --data-dir data/tokenized_autocomplete_small --tokenizer models/tokenizer_small
"""

import argparse
import logging
import math
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.config import Config
from language_model.data.token_dataset import TokenDataset
from language_model.model.gpt import GPTLanguageModel
from language_model.tokenizer_hf import HFTokenizer
from scripts.paths import AUTOCOMPLETE_TOKENIZER

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

TOKENIZER_PATH = AUTOCOMPLETE_TOKENIZER
MODEL_DIR = PROJECT_ROOT / "autocomplete_model"
DATA_DIR = PROJECT_ROOT / "data" / "tokenized_autocomplete"

BATCH_SIZE = 32
EVAL_BATCHES = 500

SAMPLE_PROMPTS = [
    "Write a function that",
    "Refactor the",
    "Add unit tests for",
    "Fix the bug where",
    "Implement a",
    "Create a REST API endpoint",
    "Optimize the",
    "Write a Python script to",
    "Debug the issue where",
    "Add error handling for",
]

# Prompts that show whether the model continues with specifics (types, edge
# cases, constraints) or with a vague one-liner.
SPECIFICITY_PROMPTS = [
    "Write a function that takes a list of",
    "Implement a binary search that",
    "Create a decorator that",
    "Write a recursive function to",
    "Implement a cache with",
    "Parse a CSV file and",
    "Write a Python class that",
    "Given a sorted array of integers,",
    "Implement rate limiting for",
    "Write a generator that yields",
]


@torch.no_grad()
def compute_perplexity(
    model, tokens: torch.Tensor, device: str, block_size: int
) -> float:
    """Compute perplexity over a token sequence."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    max_idx = len(tokens) - block_size - 1
    if max_idx <= 0:
        return float("inf")

    for _ in range(EVAL_BATCHES):
        indices = torch.randint(0, max_idx, (BATCH_SIZE,))
        x = torch.stack([tokens[i : i + block_size] for i in indices]).to(device)
        y = torch.stack([tokens[i + 1 : i + block_size + 1] for i in indices]).to(
            device
        )

        _, loss = model(x, y)
        total_loss += loss.item()
        num_batches += 1

    avg_loss = total_loss / num_batches
    return math.exp(min(avg_loss, 20))


@torch.no_grad()
def generate_completion(
    model,
    tokenizer: HFTokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int = 15,
    temperature: float = 0.2,
    top_k: int = 5,
) -> str:
    """Generate a completion for a given prompt."""
    model.eval()
    tokens = tokenizer.encode(prompt)
    input_ids = torch.tensor(
        [tokenizer.BOS_TOKEN_ID] + tokens,
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    output = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )

    generated = output[0].tolist()
    eos_id = tokenizer.EOS_TOKEN_ID
    if eos_id in generated:
        generated = generated[: generated.index(eos_id)]

    return tokenizer.decode(generated, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an autocomplete model")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Autocomplete Model Evaluation")
    logger.info("=" * 60)

    # Load checkpoint
    checkpoint_path = args.model_dir / "best_model.pth"
    if not checkpoint_path.exists():
        logger.error(f"Checkpoint not found at {checkpoint_path}")
        logger.error("Train the model first with train_autocomplete.py")
        sys.exit(1)

    device = args.device
    logger.info(f"Device: {device}")

    # Load tokenizer
    tokenizer = HFTokenizer(str(args.tokenizer))
    logger.info(f"Vocab size: {tokenizer.vocab_size}")

    # Load model
    logger.info(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    tokenizer.check_fingerprint(checkpoint.get("tokenizer"), str(checkpoint_path))

    config = Config.from_dict(checkpoint["config"])
    config.seed_everything()
    config.device = device

    model = GPTLanguageModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params:,}")
    logger.info(f"Training step: {checkpoint.get('step', '?')}")
    logger.info(f"Training val loss: {checkpoint.get('val_loss', '?')}")

    # Compute perplexity on validation set
    logger.info("-" * 40)
    logger.info("Perplexity Evaluation")
    logger.info("-" * 40)

    if (args.data_dir / "val.bin").exists():
        val_data = TokenDataset(args.data_dir, "val", config.block_size)
        tokenizer.check_fingerprint(
            val_data.tokenizer_fingerprint, f"The data in {args.data_dir}"
        )
        val_tokens = torch.from_numpy(val_data.tokens.astype(np.int64))
        ppl = compute_perplexity(model, val_tokens, device, config.block_size)
        logger.info(f"Validation perplexity: {ppl:.2f}")
    else:
        logger.warning("Validation data not found, skipping perplexity eval.")

    # Generate completions
    logger.info("-" * 40)
    logger.info("Sample Completions (temperature=0.2, top_k=5)")
    logger.info("-" * 40)

    for prompt in SAMPLE_PROMPTS:
        completion = generate_completion(
            model,
            tokenizer,
            prompt,
            device,
            max_new_tokens=15,
            temperature=0.2,
            top_k=5,
        )
        logger.info(f'  Prompt: "{prompt}"')
        logger.info(f"  -> {completion}")

    logger.info("-" * 40)
    logger.info("Specificity Completions (temperature=0.2, top_k=5)")
    logger.info("-" * 40)

    for prompt in SPECIFICITY_PROMPTS:
        completion = generate_completion(
            model,
            tokenizer,
            prompt,
            device,
            max_new_tokens=20,
            temperature=0.2,
            top_k=5,
        )
        logger.info(f'  Prompt: "{prompt}"')
        logger.info(f"  -> {completion}")

    # Test with different temperatures
    logger.info("-" * 40)
    logger.info("Temperature Comparison (prompt: 'Write a function that')")
    logger.info("-" * 40)

    test_prompt = "Write a function that"
    for temp in [0.1, 0.3, 0.5, 0.8]:
        completion = generate_completion(
            model,
            tokenizer,
            test_prompt,
            device,
            max_new_tokens=20,
            temperature=temp,
            top_k=10,
        )
        logger.info(f"  temp={temp}: {completion}")

    logger.info("=" * 60)
    logger.info("Evaluation complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
