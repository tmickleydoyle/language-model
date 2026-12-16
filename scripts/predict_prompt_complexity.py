"""Interactive and CLI prediction for prompt complexity.

Loads a trained regression model and predicts prompt complexity
as a continuous score (1-10), with category routing via thresholds.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config, setup_logging  # noqa: E402
from src.model.classification import GPTForRegression, create_regression_model  # noqa: E402
from src.tokenizer_hf import HFTokenizer  # noqa: E402

DEFAULT_MODEL_PATH = PROJECT_ROOT / "prompt_complexity_model" / "best_model.pth"
DEFAULT_TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_autocomplete"
MAX_LENGTH = 512
CATEGORIES = ["Small", "Medium", "Large"]


def load_model(
    checkpoint_path: Path | str,
    tokenizer_path: Path | str,
    device: str | None = None,
) -> Tuple:
    """Load a trained regression model.

    Returns:
        Tuple of (model, tokenizer, label_map, score_thresholds)
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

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

    model = create_regression_model(
        config,
        num_classes=checkpoint.get("num_classes", 3),
        pooling_strategy="mean",
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()

    tokenizer = HFTokenizer(str(tokenizer_path))

    label_map_raw = checkpoint.get("label_map", {})
    label_map = {v: k.capitalize() for k, v in label_map_raw.items()}

    score_thresholds = checkpoint.get(
        "score_thresholds", GPTForRegression.DEFAULT_THRESHOLDS
    )

    return model, tokenizer, label_map, score_thresholds


def predict_complexity(
    model,
    tokenizer: HFTokenizer,
    prompt_text: str,
    score_thresholds: Dict[str, float],
    max_length: int = MAX_LENGTH,
) -> Tuple[float, str]:
    """Predict prompt complexity score and category.

    Returns:
        Tuple of (score, category)
    """
    tokens = tokenizer.encode_with_special_tokens(
        prompt_text, add_bos=True, add_eos=True
    )

    if len(tokens) > max_length:
        tokens = tokens[:max_length]

    seq_len = len(tokens)
    attention_mask = [1] * seq_len

    if seq_len < max_length:
        pad_len = max_length - seq_len
        tokens = tokens + [tokenizer.PAD_TOKEN_ID] * pad_len
        attention_mask = attention_mask + [0] * pad_len

    device = next(model.parameters()).device
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
    attn_mask = torch.tensor([attention_mask], dtype=torch.long, device=device)

    scores, categories = model.predict_with_category(
        input_ids, attn_mask, thresholds=score_thresholds
    )

    return scores[0].item(), categories[0]


def display_result(prompt_text: str, score: float, category: str):
    """Display prediction results with a score bar."""
    display_text = prompt_text[:100] + "..." if len(prompt_text) > 100 else prompt_text
    print(f"\nPrompt: {display_text}")
    print(f"Score: {score:.3f}")
    print(f"Category: {category.capitalize()}")

    # Score bar spanning 1 - 10
    bar_width = 40
    range_min, range_max = 1.0, 10.0
    clamped = max(range_min, min(range_max, score))
    pos = int((clamped - range_min) / (range_max - range_min) * bar_width)

    bar = list("-" * bar_width)
    # Mark thresholds
    t1_pos = int((3.5 - range_min) / (range_max - range_min) * bar_width)
    t2_pos = int((7.5 - range_min) / (range_max - range_min) * bar_width)
    if 0 <= t1_pos < bar_width:
        bar[t1_pos] = "|"
    if 0 <= t2_pos < bar_width:
        bar[t2_pos] = "|"
    # Mark predicted score
    if 0 <= pos < bar_width:
        bar[pos] = "*"

    print(f"\n  1 [{''.join(bar)}] 10")
    print(f"     {'small':^12s}|{'medium':^18s}|{'large':^10s}")


def run_interactive_mode(model, tokenizer, score_thresholds):
    """Run interactive prediction mode."""
    print("\nPrompt Complexity Predictor (Interactive Mode)")
    print("Enter a prompt (empty line to submit, 'quit' to exit):")
    print("-" * 50)

    while True:
        try:
            lines = []
            while True:
                line = input("> " if not lines else "  ")
                if line.strip().lower() in ("quit", "exit"):
                    print("Goodbye!")
                    return
                if not line.strip() and lines:
                    break
                lines.append(line)

            prompt_text = "\n".join(lines).strip()
            if not prompt_text:
                continue

            score, category = predict_complexity(
                model, tokenizer, prompt_text, score_thresholds
            )
            display_result(prompt_text, score, category)
            print()

        except EOFError:
            print("\nGoodbye!")
            return


def main():
    parser = argparse.ArgumentParser(
        description="Predict prompt complexity (small/medium/large)"
    )
    parser.add_argument("-p", "--prompt", type=str, help="Single prompt to classify")
    parser.add_argument("-f", "--file", type=str, help="File containing prompt text")
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "-t",
        "--tokenizer",
        type=str,
        default=str(DEFAULT_TOKENIZER_PATH),
        help="Path to tokenizer directory",
    )
    parser.add_argument("-d", "--device", type=str, default=None, help="Device")
    args = parser.parse_args()

    print("Loading model...")
    model, tokenizer, label_map, score_thresholds = load_model(
        args.model, args.tokenizer, args.device
    )
    print(f"Model loaded on {next(model.parameters()).device}")

    if args.prompt:
        score, category = predict_complexity(
            model, tokenizer, args.prompt, score_thresholds
        )
        display_result(args.prompt, score, category)

    elif args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"Error: File not found: {file_path}")
            sys.exit(1)

        prompt_text = file_path.read_text().strip()
        score, category = predict_complexity(
            model, tokenizer, prompt_text, score_thresholds
        )
        display_result(prompt_text, score, category)

    else:
        run_interactive_mode(model, tokenizer, score_thresholds)


if __name__ == "__main__":
    main()
