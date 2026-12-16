#!/usr/bin/env python3
"""Evaluate the SFT model on perplexity and code generation quality.

Loads the SFT checkpoint, computes validation perplexity (masked on code tokens),
generates sample code completions, and optionally compares against the base model.

Usage:
    python scripts/eval_sft.py
    python scripts/eval_sft.py --compare-base
"""

import argparse
import logging
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config  # noqa: E402
from src.model.gpt import ModernGPTLanguageModel  # noqa: E402
from src.tokenizer_hf import HFTokenizer  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_autocomplete"
SFT_MODEL_DIR = PROJECT_ROOT / "sft_model"
BASE_MODEL_DIR = PROJECT_ROOT / "autocomplete_model"
DATA_DIR = PROJECT_ROOT / "data" / "tokenized_sft"

CONTEXT_SIZE = 512
BATCH_SIZE = 8
EVAL_BATCHES = 200

SAMPLE_PROMPTS = [
    "Write a Python function to reverse a string. ",
    "Create a function that checks if a number is prime. ",
    "Implement a binary search algorithm. ",
    "Write a function to find duplicates in a list. ",
    "Create a REST API endpoint that returns user data. ",
    "Write a function to merge two sorted arrays. ",
    "Implement a stack data structure. ",
    "Write a function to validate an email address. ",
]


def load_model(
    checkpoint_path: Path, device: str
) -> tuple[ModernGPTLanguageModel, dict]:
    """Load a model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    config = Config.from_dict(checkpoint["config"])
    config.seed_everything()
    config.device = device

    model = ModernGPTLanguageModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    return model, checkpoint


@torch.no_grad()
def compute_masked_perplexity(model, data_path: Path, device: str) -> float:
    """Compute perplexity, excluding padding tokens from loss.

    Generates pad masks on-the-fly from actual token lengths,
    matching the approach in train_sft.py's SFTDataset.get_batch().
    """
    data = torch.load(data_path, weights_only=False)
    tokens_list = data["tokens"]

    total_loss = 0.0
    num_batches = 0
    pad_token_id = 0

    for _ in range(EVAL_BATCHES):
        indices = torch.randint(len(tokens_list), (BATCH_SIZE,))

        batch_tokens = []
        batch_masks = []

        for idx in indices:
            tokens = tokens_list[idx]

            if len(tokens) > CONTEXT_SIZE + 1:
                tokens = tokens[: CONTEXT_SIZE + 1]

            real_len = len(tokens)
            pad_len = CONTEXT_SIZE + 1 - real_len

            if pad_len > 0:
                tokens = tokens + [pad_token_id] * pad_len

            # Mask: 1 for real target positions, 0 for padding
            # Shifted by 1 to align with targets (y = tokens[1:])
            pad_mask = [1] * (real_len - 1) + [0] * pad_len

            batch_tokens.append(tokens)
            batch_masks.append(pad_mask)

        tokens_tensor = torch.tensor(batch_tokens, dtype=torch.long)
        masks_tensor = torch.tensor(batch_masks, dtype=torch.float)

        x = tokens_tensor[:, :-1].to(device)
        y = tokens_tensor[:, 1:].to(device)
        loss_mask = masks_tensor.to(device)

        logits, _ = model(x, y)

        logits_flat = logits.view(-1, logits.size(-1))
        targets_flat = y.view(-1)
        mask_flat = loss_mask.view(-1)

        loss_per_token = F.cross_entropy(logits_flat, targets_flat, reduction="none")
        masked_loss = loss_per_token * mask_flat

        num_masked = mask_flat.sum()
        if num_masked > 0:
            total_loss += (masked_loss.sum() / num_masked).item()
            num_batches += 1

    if num_batches == 0:
        return float("inf")

    avg_loss = total_loss / num_batches
    return math.exp(min(avg_loss, 20))


@torch.no_grad()
def generate_completion(
    model,
    tokenizer: HFTokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_k: int = 50,
) -> str:
    """Generate a code completion for a given prompt."""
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


def detect_device() -> str:
    """Auto-detect the best available compute device."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate SFT model")
    parser.add_argument(
        "--compare-base",
        action="store_true",
        help="Compare SFT model against base model",
    )
    parser.add_argument(
        "--sft-model",
        type=str,
        default=str(SFT_MODEL_DIR / "best_model.pth"),
        help="Path to SFT model checkpoint",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=str(BASE_MODEL_DIR / "best_model.pth"),
        help="Path to base model checkpoint",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("=" * 60)
    logger.info("SFT Model Evaluation")
    logger.info("=" * 60)

    sft_path = Path(args.sft_model)
    if not sft_path.exists():
        logger.error(f"SFT checkpoint not found at {sft_path}")
        logger.error("Train the SFT model first with train_sft.py")
        sys.exit(1)

    device = detect_device()
    logger.info(f"Device: {device}")

    # Load tokenizer
    tokenizer = HFTokenizer(str(TOKENIZER_PATH))
    logger.info(f"Vocab size: {tokenizer.vocab_size}")

    # Load SFT model
    logger.info(f"Loading SFT model from {sft_path}...")
    sft_model, sft_checkpoint = load_model(sft_path, device)

    total_params = sum(p.numel() for p in sft_model.parameters())
    logger.info(f"Model parameters: {total_params:,}")
    logger.info(f"SFT epoch: {sft_checkpoint.get('epoch', '?')}")
    logger.info(f"SFT val PPL: {sft_checkpoint.get('val_ppl', '?'):.2f}")
    logger.info(f"Base model: {sft_checkpoint.get('base_model', '?')}")

    # Compute perplexity
    logger.info("-" * 40)
    logger.info("Perplexity Evaluation (masked on code tokens)")
    logger.info("-" * 40)

    val_path = DATA_DIR / "val.pt"
    if val_path.exists():
        sft_ppl = compute_masked_perplexity(sft_model, val_path, device)
        logger.info(f"SFT validation perplexity: {sft_ppl:.2f}")
    else:
        logger.warning("Validation data not found, skipping perplexity eval.")

    # Generate completions
    logger.info("-" * 40)
    logger.info("Sample Code Completions (temperature=0.7, top_k=50)")
    logger.info("-" * 40)

    for prompt in SAMPLE_PROMPTS:
        completion = generate_completion(
            sft_model,
            tokenizer,
            prompt,
            device,
            max_new_tokens=100,
            temperature=0.7,
            top_k=50,
        )
        logger.info(f'  Prompt: "{prompt}"')
        logger.info(f"  -> {completion[:300]}")
        logger.info("")

    # Compare with base model
    base_path = Path(args.base_model)
    if args.compare_base and base_path.exists():
        logger.info("-" * 40)
        logger.info("Side-by-Side Comparison: Base vs SFT")
        logger.info("-" * 40)

        logger.info(f"Loading base model from {base_path}...")
        base_model, base_checkpoint = load_model(base_path, device)
        logger.info(f"Base val PPL: {base_checkpoint.get('val_ppl', '?')}")

        for prompt in SAMPLE_PROMPTS[:4]:
            base_completion = generate_completion(
                base_model,
                tokenizer,
                prompt,
                device,
                max_new_tokens=100,
                temperature=0.7,
                top_k=50,
            )
            sft_completion = generate_completion(
                sft_model,
                tokenizer,
                prompt,
                device,
                max_new_tokens=100,
                temperature=0.7,
                top_k=50,
            )
            logger.info(f'  Prompt: "{prompt}"')
            logger.info(f"  [BASE] {base_completion[:200]}")
            logger.info(f"  [SFT]  {sft_completion[:200]}")
            logger.info("")

    elif args.compare_base:
        logger.warning(f"Base model not found at {base_path}, skipping comparison.")

    # Temperature comparison
    logger.info("-" * 40)
    logger.info("Temperature Comparison")
    logger.info("-" * 40)

    test_prompt = "Write a Python function "
    for temp in [0.2, 0.5, 0.7, 1.0]:
        completion = generate_completion(
            sft_model,
            tokenizer,
            test_prompt,
            device,
            max_new_tokens=100,
            temperature=temp,
            top_k=50,
        )
        logger.info(f"  temp={temp}: {completion[:200]}")

    logger.info("=" * 60)
    logger.info("Evaluation complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
