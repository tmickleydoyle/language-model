#!/usr/bin/env python3
"""Predict reasoning effort category of prompts using a trained classifier.

Categories: low (0-1000), medium (1001-5000), high (5001+)

Supports multiple input modes:
- Command line argument: --prompt "Solve this equation..."
- File input: --file path/to/prompt.txt
- Interactive mode: prompt for text input
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config, setup_logging
from src.model.classification import create_classification_model
from src.tokenizer_hf import HFTokenizer

DEFAULT_MODEL_PATH = PROJECT_ROOT / "reasoning_effort_model" / "best_model.pth"
DEFAULT_TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_instruct"
MAX_LENGTH = 512

CATEGORY_ORDER = {"low": 0, "medium": 1, "high": 2}


def load_model(
    checkpoint_path: Path, tokenizer_path: Path, device: str = None
) -> Tuple[torch.nn.Module, HFTokenizer, Dict[int, str]]:
    """Load trained model, tokenizer, and label map from checkpoint.

    Returns:
        Tuple of (model, tokenizer, label_map)
            label_map maps class indices to effort level strings
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {checkpoint_path}\n"
            "Run scripts/train_reasoning_effort_classifier.py first to train a model."
        )

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Reconstruct config from saved dict
    config_dict = checkpoint["config"]
    config_dict["device"] = device
    config = Config.from_dict(config_dict)
    setup_logging(config.log_level, config.log_file)
    config.seed_everything()

    # Create model with same architecture
    num_classes = checkpoint["num_classes"]
    model = create_classification_model(
        config, num_classes=num_classes, pooling_strategy="mean"
    )

    # Load trained weights
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()

    # Load tokenizer
    tokenizer = HFTokenizer(str(tokenizer_path))

    # Get label map: {effort_str: class_idx} -> {class_idx: effort_str}
    label_map_raw = checkpoint["label_map"]
    label_map = {v: k for k, v in label_map_raw.items()}

    return model, tokenizer, label_map


def predict_effort(
    model: torch.nn.Module,
    tokenizer: HFTokenizer,
    prompt_text: str,
    label_map: Dict[int, str],
    max_length: int = MAX_LENGTH,
) -> Tuple[str, Dict[str, float]]:
    """Predict reasoning effort for a prompt and return prediction with confidence scores.

    Returns:
        Tuple of (predicted_effort, confidence_scores)
            predicted_effort: The predicted effort level (e.g. "high")
            confidence_scores: Dict mapping effort levels to confidence percentages
    """
    # Tokenize input
    tokens = tokenizer.encode_with_special_tokens(
        prompt_text, add_bos=True, add_eos=True
    )

    # Truncate if needed
    if len(tokens) > max_length:
        tokens = tokens[:max_length]

    # Pad if needed
    attention_mask = [1] * len(tokens)
    padding_length = max_length - len(tokens)
    if padding_length > 0:
        tokens = tokens + [tokenizer.PAD_TOKEN_ID] * padding_length
        attention_mask = attention_mask + [0] * padding_length

    # Convert to tensors
    device = next(model.parameters()).device
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
    attention_mask = torch.tensor([attention_mask], dtype=torch.long, device=device)

    # Run inference
    with torch.no_grad():
        logits, _ = model(input_ids, attention_mask)
        probabilities = F.softmax(logits, dim=-1)

    # Get prediction
    predicted_idx = probabilities.argmax(dim=-1).item()
    predicted_effort = label_map[predicted_idx]

    # Build confidence scores dict
    confidence_scores = {}
    for idx, effort in label_map.items():
        confidence_scores[effort] = probabilities[0, idx].item() * 100

    return predicted_effort, confidence_scores


def display_result(
    prompt_text: str, predicted_effort: str, confidence_scores: Dict[str, float]
):
    """Display prediction result in a formatted way."""
    # Truncate prompt display if too long
    display_text = prompt_text.strip()
    if len(display_text) > 100:
        display_text = display_text[:97] + "..."

    top_confidence = confidence_scores[predicted_effort]

    print(f"\nPrompt: {display_text}")
    print(f"Predicted Effort: {predicted_effort} ({top_confidence:.1f}%)")
    print("\nConfidence scores:")

    sorted_scores = sorted(
        confidence_scores.items(),
        key=lambda x: CATEGORY_ORDER.get(x[0], 99),
    )
    for category, score in sorted_scores:
        bar_len = int(score / 2)
        bar = "#" * bar_len
        marker = " <--" if category == predicted_effort else ""
        print(f"  {category:>6}: {score:5.1f}% {bar}{marker}")


def run_interactive_mode(model, tokenizer, label_map):
    """Run interactive reasoning effort prediction mode."""
    print("\n" + "=" * 60)
    print("Reasoning Effort Predictor - Interactive Mode")
    print("Categories: low | medium | high")
    print("=" * 60)
    print("Enter prompts to predict effort. Type 'quit' or 'exit' to stop.")
    print("For multi-line input, end with an empty line.")
    print("=" * 60)

    while True:
        print("\nEnter prompt (or 'quit' to exit):")
        lines = []

        while True:
            try:
                line = input()
            except EOFError:
                if lines:
                    break
                return

            if line.lower() in ("quit", "exit") and not lines:
                print("\nGoodbye!")
                return

            if line == "" and lines:
                break

            lines.append(line)

        if not lines:
            continue

        prompt_text = "\n".join(lines)
        predicted_effort, confidence_scores = predict_effort(
            model, tokenizer, prompt_text, label_map
        )
        display_result(prompt_text, predicted_effort, confidence_scores)


def main():
    parser = argparse.ArgumentParser(
        description="Predict reasoning effort category of prompts (low/medium/high)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Predict effort for a prompt
  python scripts/predict_reasoning_effort.py --prompt "What is 2+2?"

  # Predict from file
  python scripts/predict_reasoning_effort.py --file prompt.txt

  # Interactive mode
  python scripts/predict_reasoning_effort.py
        """,
    )

    parser.add_argument(
        "--prompt", "-p", type=str, help="Prompt text to predict effort for"
    )
    parser.add_argument(
        "--file", "-f", type=str, help="Path to file containing prompt text"
    )
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help=f"Path to model checkpoint (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--tokenizer",
        "-t",
        type=str,
        default=str(DEFAULT_TOKENIZER_PATH),
        help=f"Path to tokenizer (default: {DEFAULT_TOKENIZER_PATH})",
    )
    parser.add_argument(
        "--device",
        "-d",
        type=str,
        choices=["cuda", "mps", "cpu"],
        default=None,
        help="Device to use for inference (default: auto-detect)",
    )

    args = parser.parse_args()

    # Load model
    print("Loading model...")
    try:
        model, tokenizer, label_map = load_model(
            Path(args.model), Path(args.tokenizer), device=args.device
        )
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print(
        f"Model loaded successfully. "
        f"Effort levels: {sorted(label_map.values(), key=lambda x: CATEGORY_ORDER.get(x, 99))}"
    )

    # Determine input mode
    if args.prompt:
        predicted_effort, confidence_scores = predict_effort(
            model, tokenizer, args.prompt, label_map
        )
        display_result(args.prompt, predicted_effort, confidence_scores)

    elif args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"Error: File not found: {file_path}")
            sys.exit(1)

        prompt_text = file_path.read_text(encoding="utf-8")
        predicted_effort, confidence_scores = predict_effort(
            model, tokenizer, prompt_text, label_map
        )
        print(f"\nFile: {file_path}")
        display_result(prompt_text, predicted_effort, confidence_scores)

    else:
        run_interactive_mode(model, tokenizer, label_map)


if __name__ == "__main__":
    main()
