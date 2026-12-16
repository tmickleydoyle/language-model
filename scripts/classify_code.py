#!/usr/bin/env python3
"""Classify code snippets using a trained GPT-based classifier.

Supports multiple input modes:
- Command line argument: --code "print('hello')"
- File input: --file path/to/code.py
- Interactive mode: prompt for code snippets
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config, setup_logging
from src.model.classification import create_classification_model
from src.tokenizer_hf import HFTokenizer

DEFAULT_MODEL_PATH = PROJECT_ROOT / "code_classifier_model" / "best_model.pth"
DEFAULT_TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_instruct"
MAX_LENGTH = 512


def load_model(
    checkpoint_path: Path,
    tokenizer_path: Path,
    device: str = None
) -> Tuple[torch.nn.Module, HFTokenizer, Dict[int, str]]:
    """Load trained model, tokenizer, and label map from checkpoint.

    Args:
        checkpoint_path: Path to the model checkpoint (.pth file)
        tokenizer_path: Path to the tokenizer directory
        device: Device to load model on (auto-detected if None)

    Returns:
        Tuple of (model, tokenizer, label_map)
            - model: The loaded GPTForSequenceClassification model
            - tokenizer: The HFTokenizer instance
            - label_map: Dict mapping class indices to language names
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at {checkpoint_path}\n"
            "Run scripts/train_code_classifier.py first to train a model."
        )

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Reconstruct config from saved dict
    config_dict = checkpoint['config']
    config_dict['device'] = device
    config = Config.from_dict(config_dict)
    setup_logging(config.log_level, config.log_file)
    config.seed_everything()

    # Create model with same architecture
    num_classes = checkpoint['num_classes']
    model = create_classification_model(
        config,
        num_classes=num_classes,
        pooling_strategy='last'
    )

    # Load trained weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Load tokenizer
    tokenizer = HFTokenizer(str(tokenizer_path))

    # Get label map (convert string keys to int if needed)
    label_map_raw = checkpoint['label_map']
    # label_map is stored as {language: index}, we need {index: language}
    label_map = {v: k for k, v in label_map_raw.items()}

    return model, tokenizer, label_map


def classify_code(
    model: torch.nn.Module,
    tokenizer: HFTokenizer,
    code_text: str,
    label_map: Dict[int, str],
    max_length: int = MAX_LENGTH
) -> Tuple[str, Dict[str, float]]:
    """Classify a code snippet and return prediction with confidence scores.

    Args:
        model: The trained classification model
        tokenizer: The tokenizer instance
        code_text: The code snippet to classify
        label_map: Dict mapping class indices to language names
        max_length: Maximum sequence length for tokenization

    Returns:
        Tuple of (predicted_label, confidence_scores)
            - predicted_label: The predicted language name
            - confidence_scores: Dict mapping language names to confidence percentages
    """
    # Tokenize input
    tokens = tokenizer.encode_with_special_tokens(code_text, add_bos=True, add_eos=True)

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
    predicted_label = label_map[predicted_idx]

    # Build confidence scores dict
    confidence_scores = {}
    for idx, label in label_map.items():
        confidence_scores[label] = probabilities[0, idx].item() * 100

    return predicted_label, confidence_scores


def classify_batch(
    model: torch.nn.Module,
    tokenizer: HFTokenizer,
    code_texts: List[str],
    label_map: Dict[int, str],
    max_length: int = MAX_LENGTH
) -> List[Tuple[str, Dict[str, float]]]:
    """Classify multiple code snippets in a batch.

    Args:
        model: The trained classification model
        tokenizer: The tokenizer instance
        code_texts: List of code snippets to classify
        label_map: Dict mapping class indices to language names
        max_length: Maximum sequence length for tokenization

    Returns:
        List of (predicted_label, confidence_scores) tuples
    """
    if not code_texts:
        return []

    # Tokenize all inputs
    all_tokens = []
    all_masks = []

    for code_text in code_texts:
        tokens = tokenizer.encode_with_special_tokens(code_text, add_bos=True, add_eos=True)

        # Truncate if needed
        if len(tokens) > max_length:
            tokens = tokens[:max_length]

        # Create attention mask
        attention_mask = [1] * len(tokens)

        # Pad if needed
        padding_length = max_length - len(tokens)
        if padding_length > 0:
            tokens = tokens + [tokenizer.PAD_TOKEN_ID] * padding_length
            attention_mask = attention_mask + [0] * padding_length

        all_tokens.append(tokens)
        all_masks.append(attention_mask)

    # Convert to tensors
    device = next(model.parameters()).device
    input_ids = torch.tensor(all_tokens, dtype=torch.long, device=device)
    attention_mask = torch.tensor(all_masks, dtype=torch.long, device=device)

    # Run inference
    with torch.no_grad():
        logits, _ = model(input_ids, attention_mask)
        probabilities = F.softmax(logits, dim=-1)

    # Build results
    results = []
    for i in range(len(code_texts)):
        predicted_idx = probabilities[i].argmax().item()
        predicted_label = label_map[predicted_idx]

        confidence_scores = {}
        for idx, label in label_map.items():
            confidence_scores[label] = probabilities[i, idx].item() * 100

        results.append((predicted_label, confidence_scores))

    return results


def display_result(code_text: str, predicted_label: str, confidence_scores: Dict[str, float]):
    """Display classification result in a formatted way.

    Args:
        code_text: The input code snippet
        predicted_label: The predicted language
        confidence_scores: Dict of language names to confidence percentages
    """
    # Truncate code display if too long
    display_code = code_text.strip()
    if len(display_code) > 80:
        display_code = display_code[:77] + "..."

    top_confidence = confidence_scores[predicted_label]

    print(f"\nCode: {display_code}")
    print(f"Predicted: {predicted_label} ({top_confidence:.1f}%)")
    print("\nConfidence scores:")

    # Sort by confidence descending
    sorted_scores = sorted(confidence_scores.items(), key=lambda x: x[1], reverse=True)
    for label, score in sorted_scores:
        print(f"  {label}: {score:.1f}%")


def run_interactive_mode(model, tokenizer, label_map):
    """Run interactive classification mode.

    Args:
        model: The trained classification model
        tokenizer: The tokenizer instance
        label_map: Dict mapping class indices to language names
    """
    print("\n" + "=" * 60)
    print("Code Language Classifier - Interactive Mode")
    print("=" * 60)
    print("Enter code snippets to classify. Type 'quit' or 'exit' to stop.")
    print("For multi-line input, end with an empty line.")
    print("=" * 60)

    while True:
        print("\nEnter code (or 'quit' to exit):")
        lines = []

        while True:
            try:
                line = input()
            except EOFError:
                if lines:
                    break
                return

            if line.lower() in ('quit', 'exit') and not lines:
                print("\nGoodbye!")
                return

            if line == "" and lines:
                break

            lines.append(line)

        if not lines:
            continue

        code_text = "\n".join(lines)
        predicted_label, confidence_scores = classify_code(
            model, tokenizer, code_text, label_map
        )
        display_result(code_text, predicted_label, confidence_scores)


def main():
    """Main entry point for the code classifier."""
    parser = argparse.ArgumentParser(
        description="Classify code snippets by programming language",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Classify inline code
  python scripts/classify_code.py --code "def hello(): print('world')"

  # Classify from file
  python scripts/classify_code.py --file example.py

  # Interactive mode
  python scripts/classify_code.py
        """
    )

    parser.add_argument(
        "--code", "-c",
        type=str,
        help="Code snippet to classify"
    )
    parser.add_argument(
        "--file", "-f",
        type=str,
        help="Path to file containing code to classify"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help=f"Path to model checkpoint (default: {DEFAULT_MODEL_PATH})"
    )
    parser.add_argument(
        "--tokenizer", "-t",
        type=str,
        default=str(DEFAULT_TOKENIZER_PATH),
        help=f"Path to tokenizer (default: {DEFAULT_TOKENIZER_PATH})"
    )
    parser.add_argument(
        "--device", "-d",
        type=str,
        choices=["cuda", "mps", "cpu"],
        default=None,
        help="Device to use for inference (default: auto-detect)"
    )

    args = parser.parse_args()

    # Load model
    print("Loading model...")
    try:
        model, tokenizer, label_map = load_model(
            Path(args.model),
            Path(args.tokenizer),
            device=args.device
        )
    except FileNotFoundError as e:
        print(f"Error: {e}")
        sys.exit(1)

    print(f"Model loaded successfully. Classes: {list(label_map.values())}")

    # Determine input mode
    if args.code:
        # Direct code input
        predicted_label, confidence_scores = classify_code(
            model, tokenizer, args.code, label_map
        )
        display_result(args.code, predicted_label, confidence_scores)

    elif args.file:
        # File input
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"Error: File not found: {file_path}")
            sys.exit(1)

        code_text = file_path.read_text(encoding='utf-8')
        predicted_label, confidence_scores = classify_code(
            model, tokenizer, code_text, label_map
        )
        print(f"\nFile: {file_path}")
        display_result(code_text, predicted_label, confidence_scores)

    else:
        # Interactive mode
        run_interactive_mode(model, tokenizer, label_map)


if __name__ == "__main__":
    main()
