"""Standalone CPU decoder for the tmd1-2b Hugging Face snapshot.

Requires torch, transformers, safetensors and tokenizers. Reads local files
only. No auto-loaded remote code, tools, or execution of generated programs.
"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from torch.nn import functional as F
from transformers import AutoModelForCausalLM


class TMD1:
    def __init__(self, directory):
        path = Path(directory)
        self.model = AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            torch_dtype=torch.float32,
        ).eval()
        self.copy = load_file(
            str(path / "span_copy" / "head.safetensors"), device="cpu"
        )
        self.tokens = Tokenizer.from_file(str(path / "tokenizer.json"))
        spec = json.loads(self.tokens.to_str())
        spec["added_tokens"] = []
        self.literal = Tokenizer.from_str(json.dumps(spec))

    def _encode(self, mode, text, suffix, limit):
        def encode(value):
            return self.literal.encode(value, add_special_tokens=False).ids

        if limit < 4:
            raise ValueError("Insufficient prompt context")
        special = self.tokens.token_to_id
        eos = self.model.config.eos_token_id
        if mode == "prefix" and text:
            return encode(text)[-limit:], eos
        if mode == "infill":
            reach = limit * 16
            following = encode(suffix[:reach])[: (limit - 3) // 4]
            before = encode(text[-reach:])[-(limit - len(following) - 3) :]
            return [
                special("<|fim_prefix|>"),
                *before,
                special("<|fim_suffix|>"),
                *following,
                special("<|fim_middle|>"),
            ], eos
        if mode != "prompt" or not text.strip():
            raise ValueError(
                "Expected a nonempty prompt, a prefix or an infill request"
            )
        start = special("<|im_start|>")
        end = special("<|im_end|>")
        ids = [
            start,
            *encode("user\n" + text.strip()),
            end,
            *encode("\n"),
            start,
            *encode("assistant\n"),
        ]
        if len(ids) > limit:
            raise ValueError("Instruction exceeds available context")
        return ids, end

    def _project(self, name, states):
        return F.linear(
            states, self.copy[name + ".weight"], self.copy.get(name + ".bias")
        )

    def _keys(self, ids, hidden):
        # Only the original prompt is eligible, never the generated answer.
        embeddings = self.model.get_input_embeddings()(ids)
        normed = F.rms_norm(embeddings, (embeddings.size(-1),))
        left, right = self._project("neighbor", normed).chunk(2, dim=-1)
        neighbors = torch.cat(
            (F.pad(left[:, :-1], (0, 0, 1, 0)), F.pad(right[:, 1:], (0, 0, 0, 1))),
            dim=-1,
        )
        return (self._project("context", hidden) + neighbors).unflatten(-1, (2, -1))

    def _span(self, keys, current):
        q = self._project("query", current).unflatten(-1, (2, -1))
        scores = torch.einsum("bhd,bshd->bhs", q, keys)[0]
        start = int(scores[0].argmax())
        end = start + int(scores[1, start:].argmax())
        return start, end

    @torch.inference_mode()
    def complete(self, text, *, mode="prompt", suffix="", max_new_tokens=144):
        """Return generated text only (not a supplied prefix/suffix), plus stop reason."""
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("Expected positive max_new_tokens")
        hf_config = self.model.config
        prompt, stop = self._encode(
            mode, text, suffix, hf_config.max_position_embeddings - max_new_tokens
        )
        input_ids = torch.tensor([prompt])
        cache = keys = None
        pending = []
        answer = []
        for _ in range(max_new_tokens):
            out = self.model.model(
                input_ids=input_ids, past_key_values=cache, use_cache=True
            )
            cache = out.past_key_values
            if keys is None:
                keys = self._keys(input_ids, out.last_hidden_state)
            current = out.last_hidden_state[:, -1]
            if not pending and self._project("gate", current).item() >= 0:
                first, last = self._span(keys, current)
                pending = prompt[first : last + 1][::-1]
            token = (
                pending.pop()
                if pending
                else int(self.model.get_output_embeddings()(current).argmax(-1).item())
            )
            if token in (stop, hf_config.eos_token_id):
                break
            answer.append(token)
            input_ids = torch.tensor([[token]])
        return dict(
            code=self.tokens.decode(answer),
            finish="length" if len(answer) == max_new_tokens else "stop",
        )
