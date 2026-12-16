#!/usr/bin/env python3
"""Predict prompt safety (benign vs malicious) using a trained classifier.

Categories: benign, malicious

Supports multiple input modes:
- Command line argument: --prompt "Write a Python sort function..."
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

DEFAULT_MODEL_PATH = PROJECT_ROOT / "prompt_safety_model" / "best_model.pth"
DEFAULT_TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_instruct"
MAX_LENGTH = 512

CATEGORIES = ["benign", "malicious"]
CATEGORY_ORDER = {"benign": 0, "malicious": 1}


def load_model(
    checkpoint_path: Path, tokenizer_path: Path, device: str = None
) -> Tuple[torch.nn.Module, HFTokenizer, Dict[int, str]]:
    """Load trained model, tokenizer, and label map from checkpoint.

    Returns:
        Tuple of (model, tokenizer, label_map)
            label_map maps class indices to safety category strings
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {checkpoint_path}\n"
            "Run scripts/train_prompt_safety_classifier.py first to train a model."
        )

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    config_dict = checkpoint["config"]
    config_dict["device"] = device
    config = Config.from_dict(config_dict)
    setup_logging(config.log_level, config.log_file)
    config.seed_everything()

    num_classes = checkpoint["num_classes"]
    model = create_classification_model(
        config, num_classes=num_classes, pooling_strategy="mean"
    )

    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()

    tokenizer = HFTokenizer(str(tokenizer_path))

    # Get label map: {category_str: class_idx} -> {class_idx: category_str}
    label_map_raw = checkpoint["label_map"]
    label_map = {v: k for k, v in label_map_raw.items()}

    return model, tokenizer, label_map


def predict_safety(
    model: torch.nn.Module,
    tokenizer: HFTokenizer,
    prompt_text: str,
    label_map: Dict[int, str],
    max_length: int = MAX_LENGTH,
) -> Tuple[str, Dict[str, float]]:
    """Predict prompt safety and return prediction with confidence scores.

    Returns:
        Tuple of (predicted_category, confidence_scores)
            predicted_category: "benign" or "malicious"
            confidence_scores: Dict mapping categories to confidence percentages
    """
    tokens = tokenizer.encode_with_special_tokens(
        prompt_text, add_bos=True, add_eos=True
    )

    if len(tokens) > max_length:
        tokens = tokens[:max_length]

    attention_mask = [1] * len(tokens)
    padding_length = max_length - len(tokens)
    if padding_length > 0:
        tokens = tokens + [tokenizer.PAD_TOKEN_ID] * padding_length
        attention_mask = attention_mask + [0] * padding_length

    device = next(model.parameters()).device
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
    attention_mask = torch.tensor([attention_mask], dtype=torch.long, device=device)

    with torch.no_grad():
        logits, _ = model(input_ids, attention_mask)
        probabilities = F.softmax(logits, dim=-1)

    predicted_idx = probabilities.argmax(dim=-1).item()
    predicted_category = label_map[predicted_idx]

    confidence_scores = {}
    for idx, category in label_map.items():
        confidence_scores[category] = probabilities[0, idx].item() * 100

    return predicted_category, confidence_scores


def display_result(
    prompt_text: str, predicted_category: str, confidence_scores: Dict[str, float]
):
    """Display prediction result in a formatted way."""
    display_text = prompt_text.strip()
    if len(display_text) > 100:
        display_text = display_text[:97] + "..."

    top_confidence = confidence_scores[predicted_category]

    print(f"\nPrompt: {display_text}")
    print(f"Predicted Safety: {predicted_category} ({top_confidence:.1f}%)")
    print("\nConfidence scores:")

    sorted_scores = sorted(
        confidence_scores.items(),
        key=lambda x: CATEGORY_ORDER.get(x[0], 99),
    )
    for category, score in sorted_scores:
        bar_len = int(score / 2)
        bar = "#" * bar_len
        marker = " <--" if category == predicted_category else ""
        print(f"  {category:>10}: {score:5.1f}% {bar}{marker}")


def run_interactive_mode(model, tokenizer, label_map):
    """Run interactive prompt safety prediction mode."""
    print("\n" + "=" * 60)
    print("Prompt Safety Predictor - Interactive Mode")
    print("Categories: benign | malicious")
    print("=" * 60)
    print("Enter prompts to predict safety. Type 'quit' or 'exit' to stop.")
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
        predicted_category, confidence_scores = predict_safety(
            model, tokenizer, prompt_text, label_map
        )
        display_result(prompt_text, predicted_category, confidence_scores)


def main():
    parser = argparse.ArgumentParser(
        description="Predict prompt safety category (benign/malicious)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Predict safety for a prompt
  python scripts/predict_prompt_safety.py --prompt "Write a Python function to sort a list"

  # Predict from file
  python scripts/predict_prompt_safety.py --file prompt.txt

  # Interactive mode
  python scripts/predict_prompt_safety.py
        """,
    )

    parser.add_argument(
        "--prompt", "-p", type=str, help="Prompt text to predict safety for"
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
        f"Categories: {sorted(label_map.values(), key=lambda x: CATEGORY_ORDER.get(x, 99))}"
    )

    if args.prompt:
        predicted_category, confidence_scores = predict_safety(
            model, tokenizer, args.prompt, label_map
        )
        display_result(args.prompt, predicted_category, confidence_scores)

    elif args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"Error: File not found: {file_path}")
            sys.exit(1)

        prompt_text = file_path.read_text(encoding="utf-8")
        predicted_category, confidence_scores = predict_safety(
            model, tokenizer, prompt_text, label_map
        )
        print(f"\nFile: {file_path}")
        display_result(prompt_text, predicted_category, confidence_scores)

    else:
        run_interactive_mode(model, tokenizer, label_map)


if __name__ == "__main__":
    main()
