"""Trainable tail of the repository's Llama-layout Qwen2.5-Coder-7B GGUF.

Only the last three blocks, final norm and output table are materialised in
float32. Only LoRA factors have gradients or optimiser state. The adapters
are exported separately from the immutable base, for both PEFT and llama.cpp.
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from language_model.config import Config
from language_model.model.gpt import (
    RMSNorm,
    RotaryPositionalEmbedding,
    TransformerBlock,
)
from scripts.export_llama import interleave_rotary_pairs, llama_names

BASE = "Qwen/Qwen2.5-Coder-7B"
CONFIG = Config(
    n_layer=28,
    n_head=28,
    n_kv_head=4,
    n_embd=3584,
    ffn_dim=18944,
    block_size=1024,
    vocab_size=151665,
    qkv_bias=True,
    qk_norm=False,
    tie_embeddings=False,
    rope_base=1000000.0,
    dropout=0,
    device="cpu",
)
FIRST = 25
TARGETS = ("q_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj")


class LoRA(nn.Module):
    def __init__(self, linear, rank):
        super().__init__()
        self.linear = linear.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, linear.in_features))
        self.b = nn.Parameter(torch.zeros(linear.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.alpha = 2 * rank

    def forward(self, x):
        return self.linear(x) + F.linear(F.linear(x, self.a), self.b) * (
            self.alpha / self.a.shape[0]
        )


def undo_interleave(tensor, heads):
    """llama.cpp uses neighbouring pairs, torch and Qwen2 use split halves."""
    return (
        tensor.reshape(heads, -1, 2, *tensor.shape[1:])
        .transpose(1, 2)
        .reshape_as(tensor)
    )


def unpack(tensor):
    """Bound dequantisation temporaries, especially for the 151665 row head."""
    import gguf

    result = torch.empty(tuple(map(int, reversed(tensor.shape))), dtype=torch.float32)
    for i in range(0, len(result), 1024):
        values = gguf.dequantize(tensor.data[i : i + 1024], tensor.tensor_type)
        result[i : i + 1024].copy_(torch.from_numpy(values.copy()))
    return result


def load_tail(path, rank):
    import gguf

    reader = gguf.GGUFReader(path)
    fields = {
        "general.architecture": "llama",
        "llama.block_count": CONFIG.n_layer,
        "llama.embedding_length": CONFIG.n_embd,
        "llama.vocab_size": CONFIG.vocab_size,
        "llama.attention.head_count": CONFIG.n_head,
        "llama.attention.head_count_kv": CONFIG.n_kv_head,
        "llama.rope.freq_base": CONFIG.rope_base,
    }
    if any(
        k not in reader.fields or reader.fields[k].contents() != v
        for k, v in fields.items()
    ):
        raise ValueError(
            "Expected the Llama export of Qwen2.5-Coder-7B, not a native Qwen GGUF"
        )
    tensors = {t.name: t for t in reader.tensors}
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA, CONFIG.n_layer)
    with torch.device("meta"):
        model = Tail(CONFIG, FIRST)
    state = {}
    expected = model.state_dict()
    for local, hf in llama_names(CONFIG).items():
        if local not in expected:
            continue
        name = names.get_name(hf, try_suffixes=(".weight", ".bias"))
        value = unpack(tensors[name])
        if ".q_proj." in local:
            value = undo_interleave(value, CONFIG.n_head)
        if ".k_proj." in local:
            value = undo_interleave(value, CONFIG.n_kv_head)
        state[local] = value
    # Recreate the non-persistent RoPE and score buffers on CPU. No random
    # output table or full-model copies are allocated.
    model.load_state_dict(state, assign=True)
    for block in model.blocks.values():
        block.attention.rope = RotaryPositionalEmbedding(
            CONFIG.head_dim, CONFIG.block_size, CONFIG.rope_base
        )
        block.attention.largest_score = torch.zeros(CONFIG.n_head)
    model.attach(rank)
    return model


class Tail(nn.Module):
    def __init__(self, config, first):
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleDict(
            {str(i): TransformerBlock(config) for i in range(first, config.n_layer)}
        )
        self.norm = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def attach(self, rank):
        self.requires_grad_(False)
        for name, module in list(self.named_modules()):
            if isinstance(module, nn.Linear) and name.split(".")[-1] in TARGETS:
                parent, attr = name.rsplit(".", 1)
                setattr(self.get_submodule(parent), attr, LoRA(module, rank))

    def forward(self, x):
        for block in self.blocks.values():
            x, _ = block(x)
        return self.norm(x)

    def factors(self):
        return {k: v for k, v in self.named_parameters() if v.requires_grad}

    def loss(self, features, targets, scale=None):
        """Sum NLL on answer tokens only. Backprop the head in short chunks."""
        hidden = self(features.unsqueeze(0))[0, -len(targets) :]
        leaf = hidden.detach().requires_grad_(scale is not None)
        total = 0.0
        for i in range(0, len(targets), 128):
            loss = F.cross_entropy(
                self.lm_head(leaf[i : i + 128]), targets[i : i + 128], reduction="sum"
            )
            total += loss.item()
            if scale is not None:
                (loss * scale).backward()
        if scale is not None:
            hidden.backward(leaf.grad)
        return total


def export(model, output: Path):
    import gguf
    from safetensors.torch import save_file

    output.mkdir(parents=True, exist_ok=True)
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA, model.config.n_layer)
    hf_names = llama_names(model.config)
    factors = model.factors()
    rank = next(iter(factors.values())).shape[0]
    alpha = 2 * rank
    config = {
        "base_model_name_or_path": BASE,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "layers_to_transform": [int(i) for i in model.blocks],
        "target_modules": list(TARGETS),
    }
    weights = {}
    writer = gguf.GGUFWriter(str(output / "adapter.gguf"), "llama")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(alpha))
    for name, parameter in factors.items():
        prefix, side = name.rsplit(".", 1)
        hf = hf_names[prefix + ".weight"]
        tensor = parameter.detach().contiguous()
        key = (
            "base_model.model."
            + hf.removesuffix(".weight")
            + ".lora_"
            + side.upper()
            + ".weight"
        )
        weights[key] = tensor
        dest = names.get_name(hf, try_suffixes=(".weight",))
        if side == "b" and prefix.endswith("q_proj"):
            tensor = interleave_rotary_pairs(tensor, model.config.n_head)
        writer.add_tensor(dest + ".lora_" + side, tensor.contiguous().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    save_file(
        weights, str(output / "adapter_model.safetensors"), metadata={"format": "pt"}
    )
    (output / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
