#!/usr/bin/env python3
"""Start from the weights of a published model.

Reads a model in the Hugging Face layout, from a directory or by its name on the
Hub, and writes it as a checkpoint of this repository's model, with its
tokenizer next to it:

  python scripts/import_hf_model.py Qwen/Qwen2.5-Coder-0.5B --output-dir code_model_qwen

What it writes is used like a model trained here:

  python scripts/complete_code.py --checkpoint code_model_qwen/best_model.pth \
      --tokenizer code_model_qwen/tokenizer infill src/app.ts --line 12

and train_autocomplete.py --init-from continues training it on your own data.

Only a model that this repository's model computes exactly is accepted: a Llama
or a Qwen2 with SiLU, an RMSNorm epsilon of 1e-6, and no biases other than on
queries, keys and values. --check compares the logits with those of
transformers' own model, which takes the memory of both models in float32.
"""

import argparse
import json
import logging
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.config import Config
from language_model.model.gpt import ARCH_VERSION, GPTLanguageModel
from language_model.tokenizer_hf import HFTokenizer
from language_model.training.lm_trainer import save_checkpoint
from scripts.export_llama import RMS_NORM_EPS, llama_names
from scripts.paths import PRETRAINED_MODELS

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

MODEL_TYPES = ("llama", "qwen2")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
DOWNLOADED = ["config.json", "*.safetensors", *TOKENIZER_FILES]
# How far the logits may be from transformers' for --check to pass
CHECK_TOLERANCE = 1e-3


def fetch(source: str, cache_dir: Path) -> Path:
    """The directory of a model: ``source`` itself, or a download of it from the Hub."""
    if Path(source).is_dir():
        return Path(source)
    from huggingface_hub import snapshot_download

    local_dir = cache_dir / source.split("/")[-1]
    return Path(
        snapshot_download(source, local_dir=local_dir, allow_patterns=DOWNLOADED)
    )


def read_weights(source_dir: Path) -> Dict[str, torch.Tensor]:
    """Every tensor of the model's .safetensors files."""
    from safetensors.torch import load_file

    weights: Dict[str, torch.Tensor] = {}
    for file in sorted(source_dir.glob("*.safetensors")):
        weights.update(load_file(str(file)))
    if not weights:
        raise ValueError(f"{source_dir} has no .safetensors weights")
    return weights


def model_config(
    settings: Dict[str, Any], weights: Dict[str, torch.Tensor], vocab_size: int
) -> Config:
    """The shape of a published model; ValueError if this repository's model is not it."""
    differences = []
    if settings.get("model_type") not in MODEL_TYPES:
        differences.append(
            f"it is a {settings.get('model_type')}, not a Llama or Qwen2"
        )
    if settings.get("hidden_act") != "silu":
        differences.append(f"its activation is {settings.get('hidden_act')}, not SiLU")
    if settings.get("rms_norm_eps") != RMS_NORM_EPS:
        differences.append(
            f"its RMSNorm epsilon is {settings.get('rms_norm_eps')}, not {RMS_NORM_EPS}"
        )
    if settings.get("mlp_bias", False):
        differences.append("its feed-forward layers have biases")
    if differences:
        raise ValueError(
            "This repository's model cannot hold these weights: "
            + "; ".join(differences)
            + "."
        )
    heads = settings["num_attention_heads"]
    return Config(
        vocab_size=vocab_size,
        n_embd=settings["hidden_size"],
        n_head=heads,
        n_kv_head=settings.get("num_key_value_heads") or heads,
        n_layer=settings["num_hidden_layers"],
        ffn_dim=settings["intermediate_size"],
        block_size=settings["max_position_embeddings"],
        dropout=0.0,
        qk_norm=False,
        qkv_bias=any(name.endswith("q_proj.bias") for name in weights),
        rope_base=float(settings.get("rope_theta", 10000.0)),
        tie_embeddings=bool(settings.get("tie_word_embeddings", False)),
        device="cpu",
    )


def model_state(
    weights: Dict[str, torch.Tensor], config: Config
) -> Dict[str, torch.Tensor]:
    """The weights under this repository's names; ValueError if any is left over."""
    names = llama_names(config)
    missing = sorted(set(names.values()) - set(weights))
    if missing:
        raise ValueError(f"The model has no {missing[0]} (and {len(missing) - 1} more)")
    state = {ours: weights.pop(theirs) for ours, theirs in names.items()}
    # Published models often pad their tables past the tokens that exist
    embedding = state["token_embedding.weight"][: config.vocab_size].clone()
    state["token_embedding.weight"] = embedding
    if config.tie_embeddings:
        state["lm_head.weight"] = embedding
        # The same table, which some files write out a second time
        weights.pop("lm_head.weight", None)
    else:
        state["lm_head.weight"] = state["lm_head.weight"][: config.vocab_size].clone()
    # What an imported model computes is, by the checks above, this version's
    state["arch_version"] = torch.tensor(ARCH_VERSION)

    # Left over: the output bias a Llama has when its queries have one, which
    # has to be zero to be dropped
    left = sorted(
        name
        for name, tensor in weights.items()
        if not (name.endswith("o_proj.bias") and not tensor.any())
    )
    if left:
        raise ValueError(
            f"This repository's model has no place for {left[0]} "
            f"(and {len(left) - 1} more)"
        )
    return state


def check_shapes(state: Dict[str, torch.Tensor], config: Config) -> None:
    """Raise ValueError unless every weight has the shape the model gives it.

    One block is built to ask, with next to no vocabulary: a model of billions
    of parameters does not have to fit in memory to be imported.
    """
    small = Config.from_dict({**config.to_dict(), "n_layer": 1, "vocab_size": 2})
    reference = GPTLanguageModel(small).state_dict()
    for name, tensor in state.items():
        if name in ("token_embedding.weight", "lm_head.weight"):
            expected = (config.vocab_size, config.n_embd)
        else:
            first_block = re.sub(r"^blocks\.\d+\.", "blocks.0.", name)
            expected = tuple(reference[first_block].shape)
        if tuple(tensor.shape) != expected:
            raise ValueError(
                f"{name} has the shape {tuple(tensor.shape)}; this repository's "
                f"model expects {expected}"
            )


def check_against_transformers(
    state: Dict[str, torch.Tensor], config: Config, source_dir: Path
) -> float:
    """The largest difference between this model's logits and transformers'."""
    from transformers import AutoModelForCausalLM

    model = GPTLanguageModel(config).eval()
    model.load_state_dict(state)
    theirs = AutoModelForCausalLM.from_pretrained(source_dir, torch_dtype=torch.float32)
    tokens = torch.randint(0, config.vocab_size, (2, 64))
    with torch.no_grad():
        ours = model(tokens)[0]
        difference = ours - theirs.eval()(tokens).logits[..., : config.vocab_size]
    return float(difference.abs().max())


def import_model(
    source_dir: Path,
    output_dir: Path,
    check: bool = False,
    published: Optional[str] = None,
) -> Path:
    """Write a published model as a checkpoint and a tokenizer; returns the checkpoint.

    ``published`` is what the model is called where it was published, for the
    record of where the weights came from (default: its directory's name).
    """
    checkpoint_path = output_dir / "best_model.pth"
    if checkpoint_path.exists():
        raise ValueError(f"{checkpoint_path} exists. Choose another --output-dir.")
    for name in ("config.json", "tokenizer.json"):
        if not (source_dir / name).exists():
            raise ValueError(f"{source_dir} has no {name}")

    tokenizer_dir = output_dir / "tokenizer"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        if (source_dir / name).exists():
            shutil.copy2(source_dir / name, tokenizer_dir / name)
    tokenizer = HFTokenizer(tokenizer_dir)

    settings = json.loads((source_dir / "config.json").read_text(encoding="utf-8"))
    weights = read_weights(source_dir)
    config = model_config(settings, weights, tokenizer.vocab_size)
    state = model_state(weights, config)

    check_shapes(state, config)
    if check:
        difference = check_against_transformers(state, config, source_dir)
        logger.info(f"Largest difference from transformers' logits: {difference:.1e}")
        if difference > CHECK_TOLERANCE:
            raise ValueError(
                f"The logits differ from transformers' by {difference:.1e}. "
                "The model is not the one this repository computes."
            )

    save_checkpoint(
        checkpoint_path,
        {
            # In the precision they were published in, not widened to float32
            "model_state_dict": state,
            "config": config.to_dict(),
            "vocab_size": config.vocab_size,
            "arch_version": ARCH_VERSION,
            "tokenizer": tokenizer.fingerprint,
            "imported_from": published or source_dir.name,
        },
    )
    parameters = config.parameter_count()["total"]
    logger.info(f"Wrote {checkpoint_path}: {parameters:,} parameters")
    logger.info(f"Its tokenizer is in {tokenizer_dir}")
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Import a published model")
    parser.add_argument(
        "source",
        help="A directory in the Hugging Face layout, or the name of a model on the Hub",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PRETRAINED_MODELS,
        help="Where a model from the Hub is downloaded to",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare the logits with transformers' own model",
    )
    args = parser.parse_args()

    published = None if Path(args.source).is_dir() else args.source
    try:
        source_dir = fetch(args.source, args.cache_dir)
        import_model(source_dir, args.output_dir, args.check, published)
    except ValueError as error:
        logger.error(str(error))
        sys.exit(1)


if __name__ == "__main__":
    main()
