#!/usr/bin/env python3
"""Quick status check for SFT training — run manually between epochs.

Loads the latest checkpoint, prints training metrics, and generates
sample code completions. Fast to run (no heavy perplexity computation).

Usage:
    python scripts/check_sft.py
    python scripts/check_sft.py --checkpoint sft_model/checkpoint_epoch_4.pth
    python scripts/check_sft.py --perplexity  # also compute val perplexity (slower)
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
    format="%(asctime)s - %(message)s",
)
logger = logging.getLogger(__name__)

TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_autocomplete"
SFT_MODEL_DIR = PROJECT_ROOT / "sft_model"
DATA_DIR = PROJECT_ROOT / "data" / "tokenized_sft"

SAMPLE_PROMPTS = [
    "Write a",
    "Create a function",
    "Implement",
    "You are given",
]


def find_latest_checkpoint(model_dir: Path) -> Path | None:
    """Find the most recently modified checkpoint."""
    best = model_dir / "best_model.pth"
    checkpoints = sorted(
        model_dir.glob("checkpoint_epoch_*.pth"),
        key=lambda p: p.stat().st_mtime,
    )

    candidates = []
    if best.exists():
        candidates.append(best)
    candidates.extend(checkpoints)

    if not candidates:
        return None

    # Return the most recently modified
    return max(candidates, key=lambda p: p.stat().st_mtime)


def detect_device() -> str:
    """Auto-detect the best available compute device."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def generate_completion(
    model,
    tokenizer: HFTokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int = 200,
    temperature: float = 0.7,
    top_k: int = 50,
) -> tuple[str, str, int]:
    """Generate a code completion and report how it stopped.

    Returns:
        (decoded_text, stop_reason, num_generated_tokens)
        stop_reason is "EOS" if the model emitted <eos>, or "MAX_TOKENS" if it
        hit the generation limit without stopping.
    """
    tokens = tokenizer.encode(prompt)
    input_len = len(tokens) + 1  # +1 for BOS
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
    new_tokens = generated[input_len:]
    num_generated = len(new_tokens)

    eos_id = tokenizer.EOS_TOKEN_ID
    if eos_id in new_tokens:
        stop_reason = "EOS"
        eos_pos = new_tokens.index(eos_id)
        num_generated = eos_pos
        generated = generated[: input_len + eos_pos]
    else:
        stop_reason = f"MAX_TOKENS ({max_new_tokens})"

    decoded = tokenizer.decode(generated, skip_special_tokens=True)
    return decoded, stop_reason, num_generated


@torch.no_grad()
def quick_perplexity(
    model, data_path: Path, device: str, num_batches: int = 50
) -> float:
    """Compute masked perplexity on a small sample of validation data.

    Generates pad masks on-the-fly from actual token lengths,
    matching the approach in train_sft.py's SFTDataset.get_batch().
    """
    data = torch.load(data_path, weights_only=False)
    tokens_list = data["tokens"]

    context_size = 512
    batch_size = 8
    pad_token_id = 0
    total_loss = 0.0
    count = 0

    for _ in range(num_batches):
        indices = torch.randint(len(tokens_list), (batch_size,))
        batch_tokens = []
        batch_masks = []

        for idx in indices:
            tokens = tokens_list[idx]

            if len(tokens) > context_size + 1:
                tokens = tokens[: context_size + 1]

            real_len = len(tokens)
            pad_len = context_size + 1 - real_len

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
            count += 1

    if count == 0:
        return float("inf")
    return math.exp(min(total_loss / count, 20))


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick SFT training status check")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Specific checkpoint to evaluate (default: latest)",
    )
    parser.add_argument(
        "--perplexity",
        action="store_true",
        help="Also compute validation perplexity (slower)",
    )
    args = parser.parse_args()

    # Find checkpoint
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    else:
        ckpt_path = find_latest_checkpoint(SFT_MODEL_DIR)

    if ckpt_path is None or not ckpt_path.exists():
        logger.error("No checkpoint found. Is training running?")
        sys.exit(1)

    device = detect_device()

    # Load checkpoint
    logger.info(f"Loading {ckpt_path.name}...")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Print training status
    epoch = checkpoint.get("epoch", "?")
    val_loss = checkpoint.get("val_loss", None)
    val_ppl = checkpoint.get("val_ppl", None)

    print()
    print("=" * 50)
    print("  SFT Training Status")
    print("=" * 50)
    print(f"  Checkpoint:  {ckpt_path.name}")
    print(f"  Epoch:       {epoch + 1 if isinstance(epoch, int) else epoch}")
    if val_loss is not None:
        print(f"  Val Loss:    {val_loss:.4f}")
    if val_ppl is not None:
        print(f"  Val PPL:     {val_ppl:.1f}")
    print(f"  Base Model:  {checkpoint.get('base_model', 'N/A')}")
    print("=" * 50)

    # List all checkpoints
    print("\n  Available checkpoints:")
    for p in sorted(SFT_MODEL_DIR.glob("*.pth")):
        marker = " <-- loaded" if p == ckpt_path else ""
        print(f"    {p.name}{marker}")

    # Load model
    config = Config.from_dict(checkpoint["config"])
    config.seed_everything()
    config.device = device

    model = ModernGPTLanguageModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    # Load tokenizer
    tokenizer = HFTokenizer(str(TOKENIZER_PATH))

    # Optional perplexity
    if args.perplexity:
        val_path = DATA_DIR / "val.pt"
        if val_path.exists():
            print("\n  Computing validation perplexity (50 batches)...")
            ppl = quick_perplexity(model, val_path, device)
            print(f"  Val PPL (sampled): {ppl:.2f}")
        else:
            print("  Val data not found, skipping perplexity.")

    # Generate samples
    print("\n" + "-" * 50)
    print("  Sample Completions")
    print("-" * 50)

    for prompt in SAMPLE_PROMPTS:
        completion, stop_reason, num_tokens = generate_completion(
            model, tokenizer, prompt, device
        )
        print(f"\n  Prompt: {prompt}")
        print(f"  Output: {completion}")
        print(f"  [{stop_reason} | {num_tokens} tokens generated]")

    print("\n" + "=" * 50)
    print()


if __name__ == "__main__":
    main()
