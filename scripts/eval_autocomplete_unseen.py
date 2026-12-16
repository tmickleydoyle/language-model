#!/usr/bin/env python3
"""Evaluate the autocomplete model on 25 unseen prompts.

Generates completions for hand-written coding prompts that are in none of the
training sets, prints them and saves them as JSON next to the model.

Usage:
  python scripts/eval_autocomplete_unseen.py --model-dir autocomplete_model_small
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.config import Config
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

UNSEEN_PROMPTS = [
    "Build a CLI tool that",
    "Parse the JSON response and",
    "Sort the linked list by",
    "Connect to the PostgreSQL database",
    "Validate the email address",
    "Convert the binary tree to",
    "Set up a WebSocket server",
    "Calculate the Fibonacci sequence",
    "Encrypt the user password using",
    "Deploy the application to",
    "Merge two sorted arrays",
    "Handle the timeout exception",
    "Serialize the object to",
    "Render the HTML template with",
    "Schedule a background task that",
    "Normalize the database schema",
    "Traverse the graph using",
    "Configure the logging middleware",
    "Stream the file contents to",
    "Authenticate the user with OAuth",
    "Generate a random UUID for",
    "Compress the image before",
    "Monitor the CPU usage and",
    "Cache the API response in",
    "Paginate the query results",
]


@torch.no_grad()
def generate_completion(
    model,
    tokenizer: HFTokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int = 50,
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


def detect_device() -> str:
    """Auto-detect the best available compute device."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Complete 25 prompts the autocomplete model has not seen"
    )
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Unseen-Prompt Evaluation (25 novel prompts)")
    logger.info("=" * 60)

    checkpoint_path = args.model_dir / "best_model.pth"
    if not checkpoint_path.exists():
        logger.error("Checkpoint not found at %s", checkpoint_path)
        logger.error("Train the model first with train_autocomplete.py")
        sys.exit(1)

    device = detect_device()
    logger.info("Device: %s", device)

    tokenizer = HFTokenizer(str(args.tokenizer))
    logger.info("Vocab size: %d", tokenizer.vocab_size)

    logger.info("Loading model from %s...", checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    config = Config.from_dict(checkpoint["config"])
    config.seed_everything()
    config.device = device

    model = GPTLanguageModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    logger.info("Model parameters: %s", f"{total_params:,}")

    logger.info("-" * 40)
    logger.info("Completions (max_new_tokens=50, temperature=0.2, top_k=5)")
    logger.info("-" * 40)

    results = []
    for i, prompt in enumerate(UNSEEN_PROMPTS, 1):
        completion = generate_completion(model, tokenizer, prompt, device)
        logger.info('[%02d] Prompt: "%s"', i, prompt)
        logger.info("     -> %s", completion)
        results.append({"prompt": prompt, "completion": completion})

    output_path = args.model_dir / "unseen_eval_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s", output_path)

    logger.info("=" * 60)
    logger.info("Evaluation complete! %d prompts processed.", len(results))
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
