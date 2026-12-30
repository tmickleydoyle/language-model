"""Fit a small GGUF adapter against the scratch Q8_0 decoder, without copying the base."""

import json
import logging
import math
import sys
from collections import Counter
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.tokenizer_hf import HFTokenizer
from scripts import train_practice as practice
from scripts.complete_python import mapped_model
from scripts.download_python_data import sha256
from scripts.export_llama import interleave_rotary_pairs, llama_names
from scripts.import_hf_model import model_state
from scripts.prepare_applications import CONTEXT, OUTPUT, TOKENIZER
from scripts.qwen_lora import TARGETS, LoRA, undo_interleave, unpack
from scripts.train_python import shape

BASE = "b0a5cb2793488e967620abee2d6b993c7a28ceaf6036a0da3427afcc6d2ca8c6"
APPLICATION_BASE = "103bd6b0cfc22d9ab92893ddfbef212fd33a9e66e450bbc153caf98934d70d36"
# Static NTK scaling for 64-dimensional heads. Round once so the GGUF and
# PyTorch use the same value, rather than changing the scale during decoding.
APPLICATION_THETA = round(10000 * (CONTEXT / 1024) ** (64 / 62))
RANK = 32
DEPTH = 3


def decoder(path, guard, *, applications=False):
    import gguf

    if sha256(path) != (APPLICATION_BASE if applications else BASE):
        raise ValueError("Expected the verified GGUF for this continuation")
    cfg = shape(16384)
    if applications:
        cfg.block_size = CONTEXT
        cfg.rope_base = APPLICATION_THETA
    reader = gguf.GGUFReader(path)
    tensors = {t.name: t for t in reader.tensors}
    mapping = gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA, cfg.n_layer)
    weights = {}
    for name in llama_names(cfg).values():
        guard()
        key = mapping.get_name(name, try_suffixes=(".weight",))
        value = unpack(tensors.pop(key))
        if ".q_proj." in name:
            value = undo_interleave(value, cfg.n_head)
        if ".k_proj." in name:
            value = undo_interleave(value, cfg.n_kv_head)
        weights[name] = value
    if tensors:
        raise ValueError("Unexpected tensors in decoder")
    return mapped_model(cfg, dict(model_state_dict=model_state(weights, cfg)))


def attach(model, depth, rank):
    model.requires_grad_(False)
    for layer in model.blocks[-depth:]:
        for name, module in list(layer.named_modules()):
            parent, _, attr = name.rpartition(".")
            if isinstance(module, torch.nn.Linear) and attr in TARGETS:
                setattr(layer.get_submodule(parent), attr, LoRA(module, rank))
    return {key: p for key, p in model.named_parameters() if p.requires_grad}


def export(cfg, weights, path, rank):
    import gguf

    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA, cfg.n_layer)
    lookup = llama_names(cfg)
    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, float(2 * rank))
    for name, weight in weights.items():
        prefix, side = name.rsplit(".", 1)
        dest = names.get_name(lookup[prefix + ".weight"], try_suffixes=(".weight",))
        tensor = weight.detach().float()
        if side == "b" and prefix.endswith("q_proj"):
            tensor = interleave_rotary_pairs(tensor, cfg.n_head)
        writer.add_tensor(dest + ".lora_" + side, tensor.contiguous().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@torch.no_grad()
def cache(model, rows, positions, guard):
    features = torch.empty(positions, model.config.n_embd, dtype=torch.float16)
    groups = practice.batches(rows, range(len(rows)), 0)
    for i, group in enumerate(groups, 1):
        guard()
        ids = pad_sequence([rows[j][0] for j in group], batch_first=True)
        hidden = practice.features(model, ids, depth=DEPTH)
        for j, seq in zip(group, hidden, strict=True):
            x, _, offset = rows[j]
            features[offset : offset + len(x)].copy_(seq[: len(x)])
        if i % 20 == 0 or i == len(groups):
            logging.info("Cache %d/%d", i, len(groups))
    return features


def train(base, tokenizer, data, output, guard, *, applications=False):
    guard()
    if output.exists():
        raise FileExistsError(output)
    torch.manual_seed(practice.SEED)
    torch.set_num_threads(3)
    tok = HFTokenizer(tokenizer)
    records = []
    limit = CONTEXT if applications else 1024
    if applications:
        tok.check_fingerprint(TOKENIZER, "v1.1")
        manifest = json.loads((data / "source.json").read_text())
        if (manifest.get("context"), manifest.get("max_new_tokens")) != (limit, OUTPUT):
            raise ValueError("Expected v1.1 application data")
    rows, splits, positions = practice.read_data(data, tok, limit, records=records)
    if applications:
        seen = set()
        for indices in splits.values():
            programs = set()
            for i in indices:
                ids, labels, _ = rows[i]
                targets = int((labels != practice.IGNORE_INDEX).sum())
                if targets > OUTPUT or len(ids) + 1 - targets > limit - OUTPUT:
                    raise ValueError(
                        "Request or completion exceeds the application budget"
                    )
                if records[i]["kind"] == "application":
                    if targets <= 1024:
                        raise ValueError("Expected a complete long application")
                    programs.add(records[i]["answer"])
            if not programs or programs & seen:
                raise ValueError("Missing or overlapping application targets")
            seen.update(programs)
    if positions > 350000 or practice.DEPTH != 2:
        raise ValueError("Unexpected feature budget or practice depth")
    model = decoder(base, guard, applications=applications)
    params = attach(model, DEPTH, RANK)
    if len(params) != 2 * DEPTH * len(TARGETS):
        raise ValueError("Wrong adapter targets")
    output.mkdir()
    meta = dict(
        base=APPLICATION_BASE if applications else BASE,
        rank=RANK,
        depth=DEPTH,
        positions=positions,
        trainable=sum(p.numel() for p in params.values()),
        course=sha256(data / "source.json"),
        seed=practice.SEED,
    )
    if applications:
        meta.update(context=limit, rope_base=APPLICATION_THETA, max_new_tokens=OUTPUT)
    logging.info("Run %s", meta)
    features = cache(model, rows, positions, guard)
    # Keep just the trainable tail and the frozen tied projection in memory.
    del model.blocks[:-DEPTH]
    weights = practice.branch_weights(rows, splits["train"], 6.0)
    validation = practice.batches(rows, splits["validation"], 0)

    def step(group, hits=None):
        inputs = []
        batch = []
        for j in group:
            x, y, start = rows[j]
            inputs.append(features[start : start + len(x)])
            batch.append((x, y))
        # A frozen third-to-last block for the first stage. Reuse the same
        # cached prefix if validation calls for opening this block as well.
        hidden = model.blocks[0](pad_sequence(inputs, batch_first=True).float())[0]
        labels = pad_sequence(
            [y for x, y in batch], batch_first=True, padding_value=practice.IGNORE_INDEX
        )
        for layer in model.blocks[1:]:
            hidden = layer(hidden)[0]
        mask = labels != practice.IGNORE_INDEX
        logits = model.lm_head(model.norm(hidden[mask]))
        expected = labels[mask]
        losses = torch.nn.functional.cross_entropy(logits, expected, reduction="none")
        if hits is not None:
            results = (logits.argmax(-1) == expected).split(mask.sum(1).tolist())
            hits.update((j, bool(v.all())) for j, v in zip(group, results, strict=True))
            return losses.sum().item()
        return (losses * torch.cat([weights[j] for j in group])).sum() / len(group)

    early = list(model.blocks[0].parameters())
    for p in early:
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(list(params.values()), lr=0.00042, foreach=False)
    best = None
    history = []
    steps = 0
    for epoch in range(1, 5):
        if epoch == 3:
            if history[-1]["exact"] >= 0.96:
                break
            for p in params.values():
                p.requires_grad_(True)
        groups = practice.batches(rows, splits["train"], epoch)
        peak = 0.00042 if epoch <= 2 else 0.00019
        for i, group in enumerate(groups, 1):
            guard()
            lr = (
                peak
                * min(1, (steps + 1) / 40)
                * (
                    0.65
                    + 0.35 * math.cos(math.pi * ((epoch - 1) % 2 + i / len(groups)) / 2)
                )
            )
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = step(group)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(params.values()), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            steps += 1
            if i % 30 == 0 or i == len(groups):
                logging.info(
                    "Epoch %d %d/%d loss %.4f", epoch, i, len(groups), loss.item()
                )
        hits = {}
        total = 0.0
        with torch.no_grad():
            for group in validation:
                guard()
                total += step(group, hits)
        counts = Counter(records[j]["kind"] for j in hits if hits[j])
        sizes = Counter(records[j]["kind"] for j in hits)
        score = sum(hits.values()) / len(hits)
        history.append(
            dict(
                epoch=epoch,
                steps=steps,
                exact=score,
                correct=counts,
                sizes=sizes,
                nll=total,
            )
        )
        logging.info("Validation %s", history[-1])
        # Exact matches on short tool replies should not decide the long-file
        # checkpoint when every application still has a token error.
        if applications:
            complete = sum(
                ok for i, ok in hits.items() if records[i]["kind"] == "application"
            )
            selection = (complete, -total, score)
        else:
            selection = (score, -total)
        if best is None or selection > best[0]:
            best = (
                selection,
                epoch,
                {name: p.detach().clone() for name, p in params.items()},
            )
    guard()
    model_file = output / "adapter.gguf"
    export(model.config, best[2], model_file, RANK)
    report = dict(**meta, selected=best[1], history=history, adapter=sha256(model_file))
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    logging.info("Selected epoch %d %s", best[1], report["adapter"])
    return report
