#!/usr/bin/env python3
"""Evaluate the autocomplete model on perplexity and completion quality.

Loads the best checkpoint, computes validation perplexity, and generates
sample completions with agentic coding prompts for qualitative inspection.
"""

import logging
import math
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config  # noqa: E402
from src.data.token_dataset import TokenDataset  # noqa: E402
from src.model.gpt import ModernGPTLanguageModel  # noqa: E402
from src.tokenizer_hf import HFTokenizer  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_autocomplete"
MODEL_DIR = PROJECT_ROOT / "autocomplete_model"
DATA_DIR = PROJECT_ROOT / "data" / "tokenized_autocomplete"

BLOCK_SIZE = 512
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

# Syntactically constrained prompts where the next 1-3 tokens are highly predictable
# (e.g., "import numpy as" → "np"), used for high-confidence generation eval.
HIGH_CONFIDENCE_PROMPTS = [
    "import numpy as",
    "def __init__(self,",
    "for i in range(",
    "if x is not",
    "from collections import",
    "except Exception as",
    "with open(filename,",
    "return self.",
    'print(f"',
    "class MyClass(",
]

# Prompts designed to test whether the model produces specific vs generic completions.
# After quality-filtered training, these should yield more detailed continuations
# (e.g. mentioning types, edge cases, constraints) rather than vague one-liners.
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
def compute_perplexity(model, tokens: torch.Tensor, device: str) -> float:
    """Compute perplexity over a token sequence."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    max_idx = len(tokens) - BLOCK_SIZE - 1
    if max_idx <= 0:
        return float("inf")

    for _ in range(EVAL_BATCHES):
        indices = torch.randint(0, max_idx, (BATCH_SIZE,))
        x = torch.stack([tokens[i : i + BLOCK_SIZE] for i in indices]).to(device)
        y = torch.stack([tokens[i + 1 : i + BLOCK_SIZE + 1] for i in indices]).to(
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


@torch.no_grad()
def generate_high_confidence(
    model,
    tokenizer: HFTokenizer,
    prompt: str,
    device: str,
    confidence_threshold: float = 0.95,
    max_new_tokens: int = 30,
) -> tuple[str, list[float], float | None]:
    """Generate tokens one at a time, stopping when confidence drops below threshold.

    Returns the completed text, a list of per-token confidences, and the
    probability of the first rejected token (None if stopped due to EOS or
    max tokens). Uses greedy decoding with no temperature scaling so that
    predictions reflect the model's raw confidence.
    """
    model.eval()
    tokens = tokenizer.encode(prompt)
    input_ids = torch.tensor(
        [tokenizer.BOS_TOKEN_ID] + tokens,
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    confidences: list[float] = []
    first_rejected_prob: float | None = None

    for _ in range(max_new_tokens):
        logits, _ = model(input_ids)
        next_logits = logits[:, -1, :]
        probs = torch.softmax(next_logits, dim=-1)
        max_prob, next_token = probs.max(dim=-1)

        if max_prob.item() < confidence_threshold:
            first_rejected_prob = max_prob.item()
            break

        if next_token.item() == tokenizer.EOS_TOKEN_ID:
            break

        confidences.append(max_prob.item())
        input_ids = torch.cat([input_ids, next_token.unsqueeze(0).unsqueeze(0)], dim=1)

    generated = input_ids[0].tolist()
    text = tokenizer.decode(generated, skip_special_tokens=True)
    return text, confidences, first_rejected_prob


def detect_device() -> str:
    """Auto-detect the best available compute device."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    logger.info("=" * 60)
    logger.info("Autocomplete Model Evaluation")
    logger.info("=" * 60)

    # Load checkpoint
    checkpoint_path = MODEL_DIR / "best_model.pth"
    if not checkpoint_path.exists():
        logger.error(f"Checkpoint not found at {checkpoint_path}")
        logger.error("Train the model first with train_autocomplete.py")
        sys.exit(1)

    device = detect_device()
    logger.info(f"Device: {device}")

    # Load tokenizer
    tokenizer = HFTokenizer(str(TOKENIZER_PATH))
    logger.info(f"Vocab size: {tokenizer.vocab_size}")

    # Load model
    logger.info(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    config = Config.from_dict(checkpoint["config"])
    config.seed_everything()
    config.device = device

    model = ModernGPTLanguageModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {total_params:,}")
    logger.info(f"Training epoch: {checkpoint.get('epoch', '?')}")
    logger.info(f"Training val PPL: {checkpoint.get('val_ppl', '?')}")

    # Compute perplexity on validation set
    logger.info("-" * 40)
    logger.info("Perplexity Evaluation")
    logger.info("-" * 40)

    if (DATA_DIR / "val.bin").exists():
        val_tokens = torch.from_numpy(
            TokenDataset(DATA_DIR, "val", BLOCK_SIZE).tokens.astype(np.int64)
        )
        ppl = compute_perplexity(model, val_tokens, device)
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

    # Specificity evaluation — tests quality-filtered training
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
