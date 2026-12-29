#!/usr/bin/env python3
"""Stream JSONL Python requests and replies. Never execute generated code."""

import argparse
import json
import re
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.config import Config
from language_model.data.code_samples import infill_prompt
from language_model.model.gpt import GPTLanguageModel, RotaryPositionalEmbedding
from language_model.tokenizer_hf import HFTokenizer
from language_model.training.lm_trainer import load_checkpoint
from scripts.download_python_data import sha256
from scripts.eval_code import write
from scripts.prepare_python import instruction_ids
from scripts.span_copy import SpanCopy, SpanDecoder


def request_ids(tokenizer, request, room):
    if not isinstance(request, dict) or room < 4:
        raise ValueError("Expected an object and at least four input tokens of context")
    mode = request.get("mode")

    def field(name):
        value = request.get(name)
        if not isinstance(value, str):
            raise ValueError(f"{name} must be a string")
        return value

    if mode == "prompt":
        text = field("prompt")
        if not text.strip():
            raise ValueError("Empty instruction")
        ids = instruction_ids(tokenizer, text)
        if len(ids) > room:
            raise ValueError("Instruction exceeds context; request fewer output tokens")
        return ids, tokenizer.special_id("<|im_end|>")
    if mode == "prefix":
        ids = tokenizer.encode_literal(field("prefix"))
        if not ids:
            raise ValueError("Empty prefix")
        return ids[-room:], tokenizer.EOS_TOKEN_ID
    if mode == "infill":
        return infill_prompt(
            tokenizer, field("prefix"), field("suffix"), max_tokens=room
        ), tokenizer.EOS_TOKEN_ID
    raise ValueError("mode must be prompt, prefix or infill")


# Marked column names are data, not generation targets. Only rewrite simple
# quoted key lookups, never arbitrary code, identifiers or the user's file.
_COLUMN = re.compile(r"`([a-zA-Z_][a-zA-Z_0-9]*)`")
_LOOKUP = re.compile(r"\[(['\"])([a-zA-Z_][a-zA-Z_0-9]*)\1\]")


def rename_columns(source, mapping):
    def replace(match):
        quote, key = match.groups()
        return f"[{quote}{mapping.get(key, key)}{quote}]"

    return _LOOKUP.sub(replace, source) if mapping else source


def bind_columns(request):
    """Represent explicitly marked field names by their order of first mention."""
    if not isinstance(request, dict):
        return request, {}
    field = "prompt" if request.get("mode") == "prompt" else "prefix"
    value = request.get(field)
    if not isinstance(value, str):
        return request, {}
    line, sep, rest = value.partition("\n")
    if field == "prefix" and not line.startswith("# "):
        return request, {}
    text = value if field == "prompt" else line
    names = list(dict.fromkeys(_COLUMN.findall(text)))
    if not names or len(names) > 2:
        return request, {}
    aliases = {name: f"field{i}" for i, name in enumerate(names, 1)}
    inverse = {alias: name for name, alias in aliases.items()}
    if any(
        name in inverse and name not in aliases
        for part in (rest, request.get("suffix", ""))
        if isinstance(part, str)
        for _, name in _LOOKUP.findall(part)
    ):
        raise ValueError("Column alias conflicts with an unmarked field")
    encoded = dict(request)
    encoded[field] = _COLUMN.sub(lambda m: f"`{aliases[m[1]]}`", text)
    if field == "prefix":
        encoded[field] += sep + rename_columns(rest, aliases)
        if isinstance(request.get("suffix"), str):
            encoded["suffix"] = rename_columns(request["suffix"], aliases)
    return encoded, inverse


def generation_inputs(config, tokenizer, request):
    if not isinstance(request, dict):
        raise ValueError("Expected a JSON object")
    count = request.get(
        "max_new_tokens", 256 if request.get("mode") == "prompt" else 64
    )
    if type(count) is not int or count < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    prompt, stop = request_ids(tokenizer, request, config.block_size - count)
    return prompt, stop, count


def complete(model, tokenizer, request, *, require_stop=False):
    restore = {}
    if getattr(model, "column_aliases", False):
        request, restore = bind_columns(request)
    prompt, stop, count = generation_inputs(model.config, tokenizer, request)
    if isinstance(getattr(model, "span_copy", None), SpanCopy):
        result = probe_batch(model, tokenizer, [(prompt, stop, count)])[0]
        if require_stop and result["finish"] != "stop":
            return ""
        return rename_columns(result["code"], restore)
    tokens, _ = write(model, prompt, count, stop)
    if tokenizer.EOS_TOKEN_ID in tokens:
        tokens = tokens[: tokens.index(tokenizer.EOS_TOKEN_ID)]
    elif require_stop and len(tokens) == count:
        # A length-limited prefix can compile even when the requested work is missing.
        return ""
    return rename_columns(tokenizer.decode(tokens), restore)


@torch.inference_mode()
def probe_batch(model, tokenizer, inputs):
    """Greedy CPU decoding. Feed each row its prompt before its own predictions.

    No left padding or shared prompt. Discard completed rows from the KV cache
    rather than allocating a second model next to the running trainer.
    """
    answers = [[] for _ in inputs]
    active = list(range(len(inputs)))
    position = min(len(ids) for ids, _, _ in inputs)
    tokens = torch.tensor([ids[:position] for ids, _, _ in inputs])
    cache = [{} for _ in model.blocks]
    spans = None
    if isinstance(getattr(model, "span_copy", None), SpanCopy):
        spans = SpanDecoder(model, inputs)
    while active:
        if spans is not None:
            choices = spans.choose(model, tokens, cache, active, position)
        else:
            logits, _ = model(tokens, kv_cache=cache)
            choices = logits[:, -1].argmax(-1).tolist()
        keep, following = [], []
        for row, index in enumerate(active):
            prompt, stop, cap = inputs[index]
            if position < len(prompt):
                token = prompt[position]
            else:
                token = choices[row]
                if token in (stop, tokenizer.EOS_TOKEN_ID):
                    continue
                answers[index].append(token)
                if len(answers[index]) == cap:
                    continue
            keep.append(row)
            following.append([token])
        if not keep:
            break
        if len(keep) != len(active):
            indices = torch.tensor(keep)
            for layer in cache:
                for key, value in layer.items():
                    layer[key] = value.index_select(0, indices)
            active = [active[row] for row in keep]
        position += 1
        tokens = torch.tensor(following)
    return [
        {
            "code": tokenizer.decode(ids),
            "finish": "length" if len(ids) == cap else "stop",
        }
        for ids, (_, _, cap) in zip(answers, inputs, strict=True)
    ]


def mapped_model(config, state):
    """Bind mapped CPU weights directly, without a full random model allocation."""
    with torch.device("meta"):
        model = GPTLanguageModel(config)
    model.load_state_dict(state["model_state_dict"], assign=True)
    # Nonpersistent inference buffers are not in the state dict.
    model.rope = RotaryPositionalEmbedding(
        config.head_dim, config.block_size, config.rope_base
    )
    for layer in model.attention_layers():
        layer.rope = model.rope
        layer.largest_score = torch.zeros(config.n_head)
    if config.tie_embeddings:
        model.lm_head.weight = model.token_embedding.weight
    model.column_aliases = (
        state.get("train_config", {}).get("practice", {}).get("column_aliases", False)
    )
    model.requires_grad_(False).eval()
    return model


def apply_practice_tail(model, state, tail):
    """Use the last saved blocks with their matching full practice checkpoint."""
    meta = state.get("train_config", {}).get("practice")
    if (
        not meta
        or tail.get("meta") != meta
        or not 1 <= meta["depth"] <= len(model.blocks)
    ):
        raise ValueError("Practice tail and checkpoint must be from the same run")
    layers = torch.nn.ModuleList([*model.blocks[-meta["depth"] :], model.norm])
    layers.load_state_dict(tail["tail"], assign=True)


def adapter_layers(
    model, tail, parent_digest, tokenizer, tool_prompt=None, *, load_spans=False
):
    """Check independent tails against their immutable base before switching."""
    meta = tail["meta"]
    depth = meta["depth"]
    if (
        not meta.get("tail_only")
        or meta["parent"] != parent_digest
        or not 1 <= depth <= len(model.blocks)
        or meta.get("tool_prompt") != tool_prompt
    ):
        raise ValueError("Adapter has the wrong parent, depth or purpose")
    tokenizer.check_fingerprint(meta["tokenizer"], "adapter")
    modules = [*model.blocks[-depth:], model.norm]
    if "span_copy" in meta:
        if (
            not load_spans
            or meta["span_copy"] != 1
            or meta.get("column_aliases")
            or tool_prompt is not None
        ):
            raise ValueError("Span adapter needs a literal code decoder")
        model.span_copy = SpanCopy(model.config.n_embd).requires_grad_(False).eval()
        modules.append(model.span_copy)
    elif isinstance(getattr(model, "span_copy", None), SpanCopy):
        raise ValueError("Cannot switch a span decoder to a plain adapter")
    return torch.nn.ModuleList(modules)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument(
        "--adapter",
        type=Path,
        help="Use a code tail trained on this parent with --tail-only",
    )
    variants.add_argument(
        "--practice-tail",
        type=Path,
        help="Use latest_tail.pth from the same practice run instead of the selected step",
    )
    args = parser.parse_args()
    torch.set_num_threads(min(3, torch.get_num_threads()))
    state = load_checkpoint(args.checkpoint)
    tokenizer = HFTokenizer(str(args.tokenizer))
    tokenizer.check_fingerprint(state.get("tokenizer"), str(args.checkpoint))
    config = Config.from_dict({**state["config"], "device": "cpu"})
    model = mapped_model(config, state)
    if args.practice_tail:
        apply_practice_tail(model, state, load_checkpoint(args.practice_tail))
    if args.adapter:
        tail = load_checkpoint(args.adapter)
        layers = adapter_layers(
            model, tail, sha256(args.checkpoint), tokenizer, load_spans=True
        )
        layers.load_state_dict(tail["tail"], assign=True)
        model.column_aliases = tail["meta"].get("column_aliases", False)
        del tail
    del state
    for line in sys.stdin:
        try:
            reply = {"code": complete(model, tokenizer, json.loads(line))}
        except ValueError as error:
            reply = {"error": str(error)}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
