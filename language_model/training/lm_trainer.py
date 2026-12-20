"""Step-based training loop for causal language models.

One loop for every model size:

- data comes from memory-mapped token files (``TokenDataset``)
- mixed precision is applied here, around the forward pass
- progress is counted in optimizer steps; checkpoints are written atomically
  every ``checkpoint_interval`` steps and resume exactly
- run under ``torchrun`` to train with DistributedDataParallel; each process
  then draws its own batches and gradients are averaged across processes
"""

import contextlib
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from ..config import Config
from ..data.token_dataset import TokenDataset
from ..model.gpt import ARCH_VERSION, LOSS_CHUNK_ELEMENTS, GPTLanguageModel
from .muon import create_muon_optimizer

logger = logging.getLogger(__name__)

# Config fields that determine the shape of the weights.
ARCHITECTURE_FIELDS = (
    "n_embd",
    "n_head",
    "n_kv_head",
    "qk_norm",
    "n_layer",
    "ffn_dim",
    "vocab_size",
    "use_moe",
    "num_experts",
)
# What a field that was added later held in every checkpoint written before it.
ARCHITECTURE_DEFAULTS = {"qk_norm": True}

EvalCallback = Callable[[GPTLanguageModel, int, Dict[str, float]], None]

# What a training step holds in memory, fitted to measurements on a CPU in
# float32. Every token of the batch keeps about this many bytes of activations
# per unit of model width in every block, until the backward pass has used them.
ACTIVATION_BYTES_PER_WIDTH = 115
# Weights, their gradients and the optimizer's state, in units of the weights
PARAMETER_COPIES = 3.5
# Logits, their float32 copy and their gradient
LOGIT_COPIES = 3


@dataclass
class TrainConfig:
    """Hyperparameters of one training run.

    The effective batch is ``batch_size * grad_accum_steps * world_size``
    sequences per optimizer step.
    """

    data_dir: str
    output_dir: str

    max_steps: int = 100_000
    batch_size: int = 16
    grad_accum_steps: int = 4

    muon_lr: float = 2e-4
    adamw_lr: float = 3e-5
    momentum: float = 0.95
    ns_steps: int = 5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    min_lr_ratio: float = 0.1
    label_smoothing: float = 0.0
    grad_clip: float = 1.0

    eval_interval: int = 2000
    eval_batches: int = 100
    eval_seed: int = 1234  # fixed validation batches so evaluations are comparable
    early_stop_patience: int = 5  # evaluations without improvement; 0 disables
    checkpoint_interval: int = 500
    log_interval: int = 25

    precision: str = "auto"  # auto | fp32 | bf16 | fp16
    compile: bool = False
    # Compute the loss a chunk of positions at a time instead of holding the
    # logits of the whole batch: less memory for a few percent more compute.
    chunked_loss: bool = True
    # Share of the machine's memory a run may need on a CPU or Apple GPU, where
    # running out means swapping until the machine stops responding. 0: no check.
    max_memory_fraction: float = 0.6
    # Largest attention score a model without QK-norm may reach. Past it the
    # queries and keys of the head are scaled back after the update. 0: no limit.
    max_attention_score: float = 100.0
    seed: int = 42


def cosine_lr(
    step: int, warmup_steps: int, total_steps: int, max_lr: float, min_lr_ratio: float
) -> float:
    """Learning rate with linear warmup and cosine decay."""
    if step < warmup_steps:
        return max_lr * step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    min_lr = max_lr * min_lr_ratio
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def resolve_precision(precision: str, device_type: str) -> Optional[torch.dtype]:
    """Autocast dtype for a precision setting, or None for full float32."""
    if precision == "auto":
        if device_type != "cuda":
            return None
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    choices = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}
    if precision not in choices:
        raise ValueError(
            f"precision must be auto, fp32, bf16 or fp16, got '{precision}'"
        )
    return choices[precision]


def autocast(device_type: str, dtype: Optional[torch.dtype]) -> Any:
    """Autocast context for the forward pass (a no-op in float32)."""
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type, dtype=dtype)


def estimate_memory(model_config: Config, cfg: TrainConfig) -> int:
    """Rough peak memory of one training step in float32, in bytes."""
    tokens = cfg.batch_size * model_config.block_size
    width = model_config.n_embd
    blocks = 1 if model_config.gradient_checkpointing else model_config.n_layer
    activations = tokens * width * ACTIVATION_BYTES_PER_WIDTH * blocks
    # What every block passes on to the next is kept either way
    activations += tokens * width * 4 * model_config.n_layer
    logits = tokens * model_config.vocab_size
    if cfg.chunked_loss:
        logits = min(logits, LOSS_CHUNK_ELEMENTS)
    parameters = model_config.parameter_count()["total"] * 4 * PARAMETER_COPIES
    return int(parameters + activations + logits * 4 * LOGIT_COPIES)


def physical_memory() -> int:
    """Bytes of memory in this machine."""
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def check_memory(model_config: Config, cfg: TrainConfig, device: torch.device) -> None:
    """Refuse a run that needs more memory than the machine can spare.

    A CUDA device fails cleanly when it runs out. A CPU or an Apple GPU keeps
    going on swap, and the whole machine with it, so the run is stopped here.
    """
    if cfg.max_memory_fraction <= 0 or device.type == "cuda":
        return
    needed, installed = estimate_memory(model_config, cfg), physical_memory()
    if needed > cfg.max_memory_fraction * installed:
        raise ValueError(
            f"This run needs about {needed / 2**30:.1f} GiB and the machine has "
            f"{installed / 2**30:.0f} GiB. Use a smaller batch_size (with more "
            "grad_accum_steps for the same update), gradient checkpointing, a "
            "shorter context or a smaller model. max_memory_fraction=0 turns "
            "this check off."
        )


def architecture_of(config: Dict[str, Any]) -> Dict[str, Any]:
    """The weight-shaping fields of a config dict (missing fields map to None)."""
    return {
        name: config.get(name, ARCHITECTURE_DEFAULTS.get(name))
        for name in ARCHITECTURE_FIELDS
    }


@torch.inference_mode()
def evaluate(
    model: GPTLanguageModel,
    dataset: TokenDataset,
    cfg: TrainConfig,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
) -> Dict[str, float]:
    """Average loss over a fixed set of validation batches.

    ``loss`` is the plain cross-entropy (its exponential is the perplexity).
    ``smoothed_loss`` applies the training label smoothing, which makes it
    comparable with the training loss but not a perplexity.
    """
    was_training = model.training
    model.eval()
    generator = torch.Generator().manual_seed(cfg.eval_seed)

    loss_sum = smoothed_sum = 0.0
    for _ in range(cfg.eval_batches):
        x, y = dataset.get_batch(cfg.batch_size, device, generator)
        with autocast(device.type, amp_dtype):
            logits, _ = model(x)
        flat_logits = logits.float().view(-1, logits.size(-1))
        targets = y.reshape(-1)
        loss_sum += F.cross_entropy(flat_logits, targets).item()
        smoothed_sum += F.cross_entropy(
            flat_logits, targets, label_smoothing=cfg.label_smoothing
        ).item()

    model.train(was_training)
    return {
        "loss": loss_sum / cfg.eval_batches,
        "smoothed_loss": smoothed_sum / cfg.eval_batches,
    }


def save_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    """Write a checkpoint so that a crash mid-write cannot corrupt ``path``.

    The payload holds tensors and plain values only, so every loader can use
    ``weights_only=True`` and a checkpoint file can never run code.
    """
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def archive_incompatible_best_model(output_dir: Path, config: Config) -> None:
    """Move an existing best_model.pth aside if it is a different architecture.

    A run must never overwrite the best checkpoint of another model; the old
    file is renamed after its shape instead.
    """
    best_path = output_dir / "best_model.pth"
    if not best_path.exists():
        return

    existing = torch.load(best_path, map_location="cpu", weights_only=True)
    old_arch = architecture_of(existing.get("config", {}))
    if old_arch == architecture_of(config.to_dict()):
        return

    version = existing.get("arch_version", 1)
    stem = (
        f"best_model_{old_arch['n_embd']}d_{old_arch['n_layer']}L_"
        f"{old_arch['vocab_size']}v_arch{version}"
    )
    archived = output_dir / f"{stem}.pth"
    suffix = 1
    while archived.exists():
        suffix += 1
        archived = output_dir / f"{stem}_{suffix}.pth"
    best_path.rename(archived)
    logger.warning(
        f"Existing best_model.pth is a different architecture ({old_arch}). "
        f"Archived it to {archived.name} rather than overwriting it."
    )


def require_same_tokenizer(
    checkpoint: Dict[str, Any], data: TokenDataset, path: Union[str, Path]
) -> None:
    """Refuse weights trained with another tokenizer than the data's.

    Token ids mean something else under another tokenizer, so the weights
    would be worse than a fresh start while looking like a head start. Data
    and checkpoints from before fingerprints were recorded are accepted.
    """
    saved, current = checkpoint.get("tokenizer"), data.tokenizer_fingerprint
    if saved is not None and current is not None and saved != current:
        raise ValueError(
            f"{path} was trained with a different tokenizer (fingerprint {saved}) "
            f"than the data (fingerprint {current})."
        )


def find_resume_checkpoint(output_dir: Path, config: Config) -> Optional[Path]:
    """Return latest_checkpoint.pth if it belongs to this architecture."""
    candidate = output_dir / "latest_checkpoint.pth"
    if not candidate.exists():
        return None

    saved = torch.load(candidate, map_location="cpu", weights_only=True)
    if saved.get("arch_version", 1) == ARCH_VERSION and architecture_of(
        saved.get("config", {})
    ) == architecture_of(config.to_dict()):
        return candidate

    logger.warning(
        f"Ignoring {candidate.name}: it was saved by a different architecture. "
        "Starting from scratch. Pass an explicit resume path to override."
    )
    return None


def train(
    model_config: Config,
    cfg: TrainConfig,
    resume: Optional[str] = None,
    on_eval: Optional[EvalCallback] = None,
    init_from: Optional[str] = None,
) -> Dict[str, Any]:
    """Train a language model.

    Args:
        model_config: Model configuration (also selects the device)
        cfg: Training hyperparameters
        resume: Checkpoint to resume from. Defaults to the output directory's
            latest_checkpoint.pth when it matches the architecture.
        on_eval: Called on the main process after every evaluation with
            (model, step, metrics)
        init_from: Checkpoint whose weights start a new run, for example to
            continue a model on different data. Unlike ``resume``, the
            optimizer, step counter and best loss start fresh. Ignored when
            the run resumes from a checkpoint of its own.

    Returns:
        Summary with the best validation loss, the step reached and the
        evaluation history.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    distributed = world_size > 1
    is_main = rank == 0

    device = torch.device(model_config.device)
    if distributed:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))

    torch.manual_seed(cfg.seed + rank)
    if device.type == "cuda":
        # Let float32 matmuls use TF32; the forward pass runs in bf16 anyway.
        torch.set_float32_matmul_precision("high")
    check_memory(model_config, cfg, device)
    output_dir = Path(cfg.output_dir)
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)

    train_data = TokenDataset(cfg.data_dir, "train", model_config.block_size)
    val_data = TokenDataset(cfg.data_dir, "val", model_config.block_size)
    if train_data.vocab_size != model_config.vocab_size:
        raise ValueError(
            f"Data was tokenized with a vocabulary of {train_data.vocab_size}, "
            f"but the model expects {model_config.vocab_size}"
        )

    model = GPTLanguageModel(model_config).to(device)
    # QK-norm keeps the attention scores bounded by itself.
    clip_scores = not model_config.qk_norm and cfg.max_attention_score > 0
    if clip_scores:
        model.record_attention_scores()
    optimizer = create_muon_optimizer(
        model,
        muon_lr=cfg.muon_lr,
        adamw_lr=cfg.adamw_lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
        ns_steps=cfg.ns_steps,
    )
    num_params = sum(p.numel() for p in model.parameters())
    data_tokens = {"train": len(train_data.tokens), "val": len(val_data.tokens)}

    step = 0
    best_val_loss = float("inf")
    evals_without_improvement = 0
    history: List[Dict[str, float]] = []
    sampler = torch.Generator().manual_seed(cfg.seed + rank)

    resume_path = (
        Path(resume) if resume else find_resume_checkpoint(output_dir, model_config)
    )
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=True)
        saved_tokens = checkpoint.get("data_tokens")
        if saved_tokens is not None and saved_tokens != data_tokens:
            raise ValueError(
                f"{resume_path} belongs to a run on other data ({saved_tokens} "
                f"tokens; {cfg.data_dir} has {data_tokens}). Continuing it here "
                "would mix two corpora under one step count. Use another output "
                "directory; pass the checkpoint as init_from there to start the "
                "new run from its weights."
            )
        require_same_tokenizer(checkpoint, train_data, resume_path)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        step = checkpoint["step"]
        best_val_loss = checkpoint["best_val_loss"]
        evals_without_improvement = checkpoint["evals_without_improvement"]
        history = checkpoint["history"]
        if is_main:
            sampler.set_state(checkpoint["sampler_state"])
        else:
            # Only the main process's sampler is checkpointed; the others
            # restart from a seed derived from the step they resume at.
            sampler.manual_seed(cfg.seed + rank + 1_000_003 * step)
        logger.info(f"Resumed from {resume_path} at step {step}")
    elif init_from is not None:
        checkpoint = torch.load(init_from, map_location=device, weights_only=True)
        require_same_tokenizer(checkpoint, train_data, init_from)
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f"Initialised weights from {init_from}")

    if is_main:
        archive_incompatible_best_model(output_dir, model_config)

    forward_model: Any = torch.compile(model) if cfg.compile else model
    if distributed:
        forward_model = DistributedDataParallel(
            forward_model, device_ids=[device.index] if device.type == "cuda" else None
        )

    amp_dtype = resolve_precision(cfg.precision, device.type)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_dtype is torch.float16)
    warmup_steps = int(cfg.max_steps * cfg.warmup_ratio)
    tokens_per_step = (
        cfg.batch_size * cfg.grad_accum_steps * world_size * model_config.block_size
    )

    if is_main:
        logger.info(f"Model parameters: {num_params:,}")
        logger.info(
            f"Training to step {cfg.max_steps:,}: {tokens_per_step:,} tokens/step, "
            f"{world_size} process(es) on {device.type}, "
            f"precision {'fp32' if amp_dtype is None else amp_dtype}"
        )

    def checkpoint_payload(val_loss: float) -> Dict[str, Any]:
        return {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "best_val_loss": best_val_loss,
            "evals_without_improvement": evals_without_improvement,
            "history": history,
            "sampler_state": sampler.get_state(),
            "val_loss": val_loss,
            "config": model_config.to_dict(),
            "train_config": asdict(cfg),
            "vocab_size": model_config.vocab_size,
            "arch_version": ARCH_VERSION,
            "data_tokens": data_tokens,
            "tokenizer": train_data.tokenizer_fingerprint,
        }

    model.train()
    optimizer.zero_grad(set_to_none=True)
    start_time = time.time()
    start_step = step
    running_loss = torch.zeros((), device=device)
    last_val_loss = history[-1]["loss"] if history else float("nan")
    stop = False

    while step < cfg.max_steps and not stop:
        # Losses stay on the device between micro-batches: reading one back
        # forces a host sync, so that happens once per optimizer step.
        step_loss = torch.zeros((), device=device)
        for _ in range(cfg.grad_accum_steps):
            x, y = train_data.get_batch(cfg.batch_size, device, sampler)
            with autocast(device.type, amp_dtype):
                _, loss = forward_model(
                    x,
                    y,
                    label_smoothing=cfg.label_smoothing,
                    return_logits=not cfg.chunked_loss,
                )
            loss = loss / cfg.grad_accum_steps
            scaler.scale(loss).backward()
            step_loss += loss.detach()
        if not torch.isfinite(step_loss):
            raise RuntimeError(f"Non-finite training loss at step {step}")
        running_loss += step_loss

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.lr = cosine_lr(
            step, warmup_steps, cfg.max_steps, cfg.muon_lr, cfg.min_lr_ratio
        )
        optimizer.adamw_lr = cosine_lr(
            step, warmup_steps, cfg.max_steps, cfg.adamw_lr, cfg.min_lr_ratio
        )
        scaler.step(optimizer)
        scaler.update()
        if clip_scores:
            if distributed:
                # Every process has to scale its copy of the weights alike
                for layer in model.attention_layers():
                    dist.all_reduce(layer.largest_score, op=dist.ReduceOp.MAX)
            model.clip_attention_scores(cfg.max_attention_score)
        optimizer.zero_grad(set_to_none=True)
        step += 1

        if is_main and step % cfg.log_interval == 0:
            elapsed = time.time() - start_time
            logger.info(
                f"  step {step:,}/{cfg.max_steps:,} | "
                f"loss {running_loss.item() / cfg.log_interval:.4f} | "
                f"lr {optimizer.lr:.2e} | "
                f"{(step - start_step) * tokens_per_step / elapsed:,.0f} tok/s"
                + (
                    f" | largest attention score {model.largest_attention_score():.0f}"
                    if clip_scores
                    else ""
                )
            )
            running_loss.zero_()

        at_eval = step % cfg.eval_interval == 0 or step == cfg.max_steps
        if at_eval and is_main:
            metrics = evaluate(model, val_data, cfg, device, amp_dtype)
            metrics["step"] = step
            history.append(metrics)
            last_val_loss = metrics["loss"]
            logger.info(
                f"step {step:,} | val loss {metrics['loss']:.4f} "
                f"(ppl {math.exp(min(metrics['loss'], 20)):.2f}) | "
                f"smoothed {metrics['smoothed_loss']:.4f}"
            )

            if metrics["loss"] < best_val_loss:
                best_val_loss = metrics["loss"]
                evals_without_improvement = 0
                save_checkpoint(
                    output_dir / "best_model.pth", checkpoint_payload(last_val_loss)
                )
                logger.info("  New best model")
            else:
                evals_without_improvement += 1
                logger.info(
                    f"  No improvement for {evals_without_improvement} evaluation(s)"
                )
                stop = 0 < cfg.early_stop_patience <= evals_without_improvement

            if on_eval is not None:
                on_eval(model, step, metrics)

        if at_eval and distributed:
            # Every process has to agree on whether to stop, and reports the
            # same best loss.
            # NCCL only moves CUDA tensors
            shared = torch.tensor(
                [float(stop), best_val_loss],
                dtype=torch.float64,
                device=device if device.type == "cuda" else None,
            )
            dist.broadcast(shared, src=0)
            stop, best_val_loss = bool(shared[0].item()), shared[1].item()

        if is_main and (
            step % cfg.checkpoint_interval == 0 or step == cfg.max_steps or stop
        ):
            save_checkpoint(
                output_dir / "latest_checkpoint.pth", checkpoint_payload(last_val_loss)
            )

    if stop and is_main:
        logger.info("Early stopping triggered")

    summary = {
        "best_val_loss": best_val_loss,
        "best_val_ppl": math.exp(min(best_val_loss, 20)),
        "steps": step,
        "training_time_minutes": (time.time() - start_time) / 60,
        "total_params": num_params,
        "vocab_size": model_config.vocab_size,
        "history": history,
        "hyperparameters": asdict(cfg),
    }
    if is_main:
        with open(output_dir / "metrics.json", "w") as f:
            json.dump(summary, f, indent=2)
    if distributed:
        dist.destroy_process_group()
    return summary
