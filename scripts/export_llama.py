#!/usr/bin/env python3
"""Export a model as a Llama, for llama.cpp, Ollama, MLX and transformers.

A model trained with --no-qk-norm is a Llama in everything but the names of its
weights. This writes it out under those names:

- a Hugging Face directory: the weights, the configuration, the tokenizer with
  its chat template, generation defaults and a model card. transformers and
  mlx_lm load it with from_pretrained, and it can go to the Hub as it is.
- with --gguf, a GGUF file for llama.cpp, in 32-bit floats. llama-quantize
  turns it into the 4-bit file that fits a laptop.

Usage:
  pip install -e ".[llama]"
  python scripts/export_llama.py --gguf
  llama-quantize code_model/llama/model.gguf code_model/llama/model-q4.gguf Q4_K_M
  llama-server -m code_model/llama/model-q4.gguf
  huggingface-cli upload your-name/your-model code_model/llama

Output: code_model/llama/ (next to the checkpoint, with --checkpoint)
"""

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from tokenizers import Tokenizer
from tokenizers.processors import TemplateProcessing

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.config import Config
from language_model.tokenizer_hf import HFTokenizer
from scripts.paths import CODE_MODEL, CODE_TOKENIZER

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT = CODE_MODEL / "best_model.pth"

# Fixed by the model code: RMSNorm's epsilon and the base of the RoPE frequencies
RMS_NORM_EPS = 1e-6
ROPE_BASE = 10000.0

# ChatML, the turns pretokenize_code.py writes edit samples in
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def load_llama(
    checkpoint_path: Path, tokenizer_path: Path
) -> Tuple[Config, Dict[str, Any], HFTokenizer]:
    """Read a checkpoint that is a Llama; raises ValueError for one that is not.

    Returns the model's shape, the checkpoint and the tokenizer.
    """
    # Mapped, not read: the optimizer's state is in the file too and is not needed.
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True, mmap=True
    )
    config = Config.from_dict(checkpoint["config"])
    if config.qk_norm or config.use_moe:
        raise ValueError(
            f"{checkpoint_path} is not a Llama: it was trained with "
            f"{'QK-norm' if config.qk_norm else 'a mixture of experts'}. "
            "Train with --no-qk-norm and without experts to export a model."
        )
    tokenizer = HFTokenizer(tokenizer_path)
    tokenizer.check_fingerprint(checkpoint.get("tokenizer"), str(checkpoint_path))
    return config, checkpoint, tokenizer


def llama_tensors(
    state: Dict[str, torch.Tensor], n_layer: int
) -> Dict[str, torch.Tensor]:
    """The weights under the names transformers gives the weights of a Llama.

    The output projection is left out: it is the embedding table, and both
    transformers and llama.cpp tie the two when it is missing.
    """
    tensors = {
        "model.embed_tokens.weight": state["token_embedding.weight"],
        "model.norm.weight": state["norm.weight"],
    }
    for layer in range(n_layer):
        ours, theirs = f"blocks.{layer}", f"model.layers.{layer}"
        for name in "qkvo":
            tensors[f"{theirs}.self_attn.{name}_proj.weight"] = state[
                f"{ours}.attention.{name}_proj.weight"
            ]
        for name in ("gate", "up", "down"):
            tensors[f"{theirs}.mlp.{name}_proj.weight"] = state[
                f"{ours}.feed_forward.{name}_proj.weight"
            ]
        tensors[f"{theirs}.input_layernorm.weight"] = state[
            f"{ours}.attention_norm.weight"
        ]
        tensors[f"{theirs}.post_attention_layernorm.weight"] = state[
            f"{ours}.ffn_norm.weight"
        ]
    return tensors


def llama_config(config: Config, tokenizer: HFTokenizer) -> Dict[str, Any]:
    """The model's shape as a transformers LlamaConfig."""
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": config.vocab_size,
        "hidden_size": config.n_embd,
        "intermediate_size": config.ffn_dim,
        "num_hidden_layers": config.n_layer,
        "num_attention_heads": config.n_head,
        "num_key_value_heads": config.n_kv_head,
        "max_position_embeddings": config.block_size,
        "rms_norm_eps": RMS_NORM_EPS,
        "rope_theta": ROPE_BASE,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": True,
        "bos_token_id": tokenizer.BOS_TOKEN_ID,
        "eos_token_id": tokenizer.EOS_TOKEN_ID,
        "pad_token_id": tokenizer.PAD_TOKEN_ID,
        "torch_dtype": "float32",
    }


def tokenizer_config(config: Config, tokenizer: HFTokenizer) -> Dict[str, Any]:
    """How the tokenizer is used: its special tokens and the chat template.

    A code model's samples do not start with <bos>, every other text does.
    """
    settings: Dict[str, Any] = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": tokenizer.BOS_TOKEN,
        "eos_token": tokenizer.EOS_TOKEN,
        "pad_token": tokenizer.PAD_TOKEN,
        "unk_token": tokenizer.UNK_TOKEN,
        "add_bos_token": not tokenizer.has_code_tokens,
        "add_eos_token": False,
        "clean_up_tokenization_spaces": False,
        "model_max_length": config.block_size,
        # What the model's forward pass takes, so that model(**tokenizer(text)) works
        "model_input_names": ["input_ids", "attention_mask"],
    }
    if tokenizer.has_code_tokens:
        settings["chat_template"] = CHAT_TEMPLATE
    return settings


def generation_config(tokenizer: HFTokenizer) -> Dict[str, Any]:
    """Where generation stops: at <eos>, and for a code model at the end of a turn."""
    stops = [tokenizer.EOS_TOKEN_ID]
    if tokenizer.has_code_tokens:
        stops.append(tokenizer.special_id("<|im_end|>"))
    return {
        "bos_token_id": tokenizer.BOS_TOKEN_ID,
        "eos_token_id": stops,
        "pad_token_id": tokenizer.PAD_TOKEN_ID,
    }


CARD_HEADER = """---
library_name: transformers
pipeline_tag: text-generation
tags:
- llama
{tags}---

# {name}

A Llama with {parameters:,} parameters: {n_layer} layers, {n_embd} wide,
{n_head} query heads over {n_kv_head} for keys and values, a context of
{block_size} tokens and a byte-level BPE vocabulary of {vocab_size}. Trained
from scratch with
[language-model](https://github.com/tmickleydoyle/language-model){progress}.

## Use

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "your-name/{name}"  # or the directory this file is in
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path)


def write(prompt, max_new_tokens=64):
    inputs = tokenizer(prompt, return_tensors="pt")
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new = output[0, inputs.input_ids.shape[1] :]
    return tokenizer.decode(new, skip_special_tokens=True)
```
"""

CARD_CODE = """
The model was trained on three kinds of prompt, and each is used the way it
was trained.

**Fill in at a cursor.** What is before the cursor and what is after it; the
model writes what goes in between:

```python
before = "export function total(items: Item[]) {\\n  return "
after = "\\n}\\n"
write(f"<|fim_prefix|>{before}<|fim_suffix|>{after}<|fim_middle|>")
```

**Change a file.** A request, then the file under its path. The answer is
search/replace blocks, or "No changes needed.":

```python
request = "Use numeric ids\\n<|file_sep|>src/load.ts\\n" + open("src/load.ts").read()
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": request}], tokenize=False, add_generation_prompt=True
)
write(prompt, max_new_tokens=256)
```

**Continue a file.** A repository, a path, and how the file starts:

```python
write("<|repo_name|>me/shop\\n<|file_sep|>src/cart.ts\\nimport ")
```

Text that contains the name of a special token, such as `<eos>`, has to be
encoded as text: `tokenizer(text, split_special_tokens=True)`.

## llama.cpp

`model.gguf`, if it is here, is the same model for llama.cpp. Its `/infill` and
chat endpoints build these prompts by themselves.
"""

CARD_TEXT = """
The model continues text: `write("Once upon a time")`.
"""


def model_card(
    name: str, config: Config, tokenizer: HFTokenizer, checkpoint: Dict[str, Any]
) -> str:
    """The README the Hub shows for the model: what it is and how to use it."""
    progress = ""
    step, loss = checkpoint.get("step"), checkpoint.get("best_val_loss")
    if step is not None and loss is not None:
        progress = f" for {step:,} steps, to a validation loss of {loss:.2f}"
    header = CARD_HEADER.format(
        name=name,
        tags="- code\n" if tokenizer.has_code_tokens else "",
        parameters=config.parameter_count()["total"],
        n_layer=config.n_layer,
        n_embd=config.n_embd,
        n_head=config.n_head,
        n_kv_head=config.n_kv_head,
        block_size=config.block_size,
        vocab_size=config.vocab_size,
        progress=progress,
    )
    return header + (CARD_CODE if tokenizer.has_code_tokens else CARD_TEXT)


def write_hugging_face(
    output_dir: Path,
    config: Config,
    checkpoint: Dict[str, Any],
    tokenizer: HFTokenizer,
    tokenizer_file: Path,
) -> None:
    """Write the directory transformers and mlx_lm load a Llama from."""
    from safetensors.torch import save_file

    tensors = llama_tensors(checkpoint["model_state_dict"], config.n_layer)
    save_file(
        {name: tensor.contiguous() for name, tensor in tensors.items()},
        str(output_dir / "model.safetensors"),
        metadata={"format": "pt"},
    )

    settings = tokenizer_config(config, tokenizer)
    if settings["add_bos_token"]:
        # transformers starts a text with <bos> only if the tokenizer file says so
        with_bos = Tokenizer.from_file(str(tokenizer_file))
        with_bos.post_processor = TemplateProcessing(
            single=f"{tokenizer.BOS_TOKEN} $A",
            special_tokens=[(tokenizer.BOS_TOKEN, tokenizer.BOS_TOKEN_ID)],
        )
        with_bos.save(str(output_dir / "tokenizer.json"))
    else:
        shutil.copy2(tokenizer_file, output_dir / "tokenizer.json")

    for name, content in (
        ("config.json", llama_config(config, tokenizer)),
        ("tokenizer_config.json", settings),
        ("generation_config.json", generation_config(tokenizer)),
    ):
        with open(output_dir / name, "w") as f:
            json.dump(content, f, indent=2)
    card = model_card(output_dir.parent.name, config, tokenizer, checkpoint)
    (output_dir / "README.md").write_text(card, encoding="utf-8")


def vocabulary(tokenizer_file: Path) -> Tuple[List[str], List[bool], List[str]]:
    """Every token by id, whether it is a special token, and the BPE merges."""
    with open(tokenizer_file, encoding="utf-8") as f:
        spec = json.load(f)
    tokens = sorted(spec["model"]["vocab"], key=spec["model"]["vocab"].get)
    special = {added["id"] for added in spec["added_tokens"] if added["special"]}
    merges = [
        merge if isinstance(merge, str) else " ".join(merge)
        for merge in spec["model"]["merges"]
    ]
    return tokens, [index in special for index in range(len(tokens))], merges


def write_gguf(
    path: Path,
    config: Config,
    tensors: Dict[str, torch.Tensor],
    tokenizer: HFTokenizer,
    tokenizer_file: Path,
) -> None:
    """Write the model and its tokenizer as one GGUF file for llama.cpp."""
    import gguf

    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_name(path.parent.parent.name)
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)
    writer.add_vocab_size(config.vocab_size)
    writer.add_context_length(config.block_size)
    writer.add_embedding_length(config.n_embd)
    writer.add_block_count(config.n_layer)
    writer.add_feed_forward_length(config.ffn_dim)
    writer.add_head_count(config.n_head)
    writer.add_head_count_kv(config.n_kv_head)
    writer.add_layer_norm_rms_eps(RMS_NORM_EPS)
    writer.add_rope_freq_base(ROPE_BASE)
    writer.add_rope_dimension_count(config.head_dim)

    # A byte-level BPE with GPT-2's rule for splitting text before merging,
    # which is what train_autocomplete_tokenizer.py builds.
    tokens, special, merges = vocabulary(tokenizer_file)
    settings = tokenizer_config(config, tokenizer)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")
    writer.add_token_list(tokens)
    writer.add_token_types(
        [gguf.TokenType.CONTROL if s else gguf.TokenType.NORMAL for s in special]
    )
    writer.add_token_merges(merges)
    writer.add_bos_token_id(tokenizer.BOS_TOKEN_ID)
    writer.add_eos_token_id(tokenizer.EOS_TOKEN_ID)
    writer.add_unk_token_id(tokenizer.UNK_TOKEN_ID)
    writer.add_pad_token_id(tokenizer.PAD_TOKEN_ID)
    writer.add_add_bos_token(settings["add_bos_token"])
    writer.add_add_eos_token(False)
    if "chat_template" in settings:
        writer.add_chat_template(settings["chat_template"])

    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA, config.n_layer)
    for name, tensor in tensors.items():
        if name.endswith("q_proj.weight"):
            tensor = interleave_rotary_pairs(tensor, config.n_head)
        elif name.endswith("k_proj.weight"):
            tensor = interleave_rotary_pairs(tensor, config.n_kv_head)
        gguf_name = names.get_name(name, try_suffixes=(".weight",))
        writer.add_tensor(gguf_name, tensor.float().numpy())

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def interleave_rotary_pairs(weight: torch.Tensor, n_head: int) -> torch.Tensor:
    """Reorder a query or key projection for llama.cpp's rotary embedding.

    This model rotates feature i of a head with feature i + head_dim / 2;
    llama.cpp rotates neighbours. Interleaving the two halves of every head's
    output features makes the same pairs neighbours.
    """
    rows, columns = weight.shape
    halves = weight.reshape(n_head, 2, rows // n_head // 2, columns)
    return halves.transpose(1, 2).reshape(rows, columns)


def export(
    checkpoint_path: Path, tokenizer_path: Path, output_dir: Path, gguf: bool = False
) -> Path:
    """Export a checkpoint; returns the directory written."""
    config, checkpoint, tokenizer = load_llama(checkpoint_path, tokenizer_path)
    tokenizer_file = (
        tokenizer_path / "tokenizer.json" if tokenizer_path.is_dir() else tokenizer_path
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_hugging_face(output_dir, config, checkpoint, tokenizer, tokenizer_file)
    logger.info(f"Wrote a LlamaForCausalLM to {output_dir}")
    if gguf:
        tensors = llama_tensors(checkpoint["model_state_dict"], config.n_layer)
        write_gguf(
            output_dir / "model.gguf", config, tensors, tokenizer, tokenizer_file
        )
        logger.info(f"Wrote {output_dir / 'model.gguf'}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a model as a Llama")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=CODE_TOKENIZER,
        help="Tokenizer the model was trained with",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Directory to write (default: llama/ next to the checkpoint)",
    )
    parser.add_argument(
        "--gguf", action="store_true", help="Also write model.gguf for llama.cpp"
    )
    args = parser.parse_args()

    if not args.checkpoint.exists():
        logger.error(f"Checkpoint not found: {args.checkpoint}")
        sys.exit(1)
    try:
        export(
            args.checkpoint,
            args.tokenizer,
            args.output or args.checkpoint.parent / "llama",
            args.gguf,
        )
    except ValueError as error:
        logger.error(str(error))
        sys.exit(1)


if __name__ == "__main__":
    main()
