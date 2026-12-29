"""Decoder-only transformer language model.

One block design is used at every scale; only the numbers in the config change:

- pre-norm residual blocks with RMSNorm
- grouped-query attention with rotary position embeddings (RoPE) and, unless
  ``config.qk_norm`` is off, QK-norm. Without QK-norm the model is a Llama.
- SwiGLU feed-forward, or a mixture of SwiGLU experts when ``config.use_moe``
- tied input/output embeddings, unless ``config.tie_embeddings`` is off
- key/value caching for generation; for training, optional gradient
  checkpointing and a backward pass that goes one block at a time

Mixed precision is owned by the training loop (wrap the forward pass in
``torch.autocast``); the model itself never changes dtype policy, and the loss is
always computed in float32.
"""

import logging
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

logger = logging.getLogger(__name__)

# Bumped whenever existing weights would compute a different function.
# v1 rotated queries/keys by head index instead of token position, so v1
# checkpoints carry no positional signal and cannot be reused.
ARCH_VERSION = 2

# One entry per layer; an attention layer stores its rotated keys and values here.
KVCache = List[Dict[str, torch.Tensor]]
QKObserver = Callable[[torch.Tensor, torch.Tensor], None]

# Most logits held at once by the chunked training loss (128 MiB of float32).
# Full logits are batch * seq * vocab floats, which outgrows every other
# activation as the vocabulary and context grow.
LOSS_CHUNK_ELEMENTS = 2**25

# Target id of a position that carries no loss (the default of F.cross_entropy).
IGNORE_INDEX = -100

# Positions of one sequence on which the largest attention score is measured
SCORE_SAMPLE = 1024


class VersionedModule(nn.Module):
    """Module whose state dict records the architecture version it was saved with."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("arch_version", torch.tensor(ARCH_VERSION))

    def _load_from_state_dict(
        self, state_dict: Dict[str, Any], prefix: str, *args: Any, **kwargs: Any
    ) -> None:
        found = state_dict.get(prefix + "arch_version")
        if found is None or int(found) != ARCH_VERSION:
            saved = "1 (unversioned)" if found is None else str(int(found))
            raise RuntimeError(
                f"Checkpoint was saved with architecture version {saved}; this code "
                f"is version {ARCH_VERSION}. The weights would compute a different "
                "function, so the checkpoint has to be retrained."
            )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class RMSNorm(nn.Module):
    """Root mean square layer normalization.

    Args:
        dim: Input dimension
        eps: Small value for numerical stability
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMS normalization."""
        # The mean of squares overflows in half precision, so normalise in float32.
        x32 = x.float()
        normed = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight


class RotaryPositionalEmbedding(nn.Module):
    """Rotary positional embedding (RoPE).

    Rotates feature pairs by an angle proportional to the token position, so
    the query/key dot product depends only on relative position. Feature i is
    paired with feature i + dim/2, which keeps both halves contiguous in memory.

    The sequence axis must be second to last: pass ``(batch, heads, seq, dim)``.

    Args:
        dim: Feature dimension being rotated (the attention head dimension)
        max_seq_len: Number of positions to precompute
        base: Base of the geometric frequency progression
    """

    cos: torch.Tensor
    sin: torch.Tensor

    def __init__(self, dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"RoPE needs an even dimension, got {dim}")
        self.dim = dim
        self.max_seq_len = max_seq_len

        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        angles = torch.outer(torch.arange(max_seq_len).float(), inv_freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Rotate ``x`` of shape ``(..., seq_len, dim)``.

        Args:
            x: Queries or keys with the sequence on the second-to-last axis
            offset: Position of the first token of ``x`` (non-zero when decoding
                with a key/value cache)
        """
        seq_len = x.shape[-2]
        if offset + seq_len > self.max_seq_len:
            raise ValueError(
                f"Position {offset + seq_len} exceeds the RoPE table "
                f"({self.max_seq_len})"
            )
        cos = self.cos[offset : offset + seq_len].to(x.dtype)
        sin = self.sin[offset : offset + seq_len].to(x.dtype)
        first, second = x.chunk(2, dim=-1)
        return torch.cat(
            (first * cos - second * sin, first * sin + second * cos), dim=-1
        )


class GroupedQueryAttention(nn.Module):
    """Causal grouped-query attention with RoPE and optional QK-norm.

    Uses ``n_kv_head`` key/value heads shared across ``n_head`` query heads, which
    shrinks the key/value projections and the generation cache by
    ``n_head / n_kv_head``.

    Args:
        config: Model configuration
        rope: Position table to share with other layers (created if omitted)
    """

    largest_score: torch.Tensor

    def __init__(
        self, config: Any, rope: Optional[RotaryPositionalEmbedding] = None
    ) -> None:
        super().__init__()

        self.n_embd = config.n_embd
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = config.n_embd // config.n_head
        self.n_rep = self.n_head // self.n_kv_head
        self.attn_dropout = config.dropout

        kv_dim = self.n_kv_head * self.head_dim
        bias = config.qkv_bias
        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=bias)
        self.k_proj = nn.Linear(config.n_embd, kv_dim, bias=bias)
        self.v_proj = nn.Linear(config.n_embd, kv_dim, bias=bias)
        self.o_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.o_proj._is_residual_projection = True  # type: ignore[assignment]

        self.qk_norm = config.qk_norm
        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

        # The largest attention score of each query head in the last training
        # batch, kept when record_scores is on (see clip_scores).
        self.record_scores = False
        self.register_buffer(
            "largest_score", torch.zeros(self.n_head), persistent=False
        )

        self.rope = (
            rope
            if rope is not None
            else RotaryPositionalEmbedding(
                self.head_dim, config.block_size, config.rope_base
            )
        )

    def _expand_kv(self, x: torch.Tensor) -> torch.Tensor:
        """Repeat each key/value head for the query heads in its group."""
        if self.n_rep == 1:
            return x
        batch_size, _, seq_len, _ = x.shape
        return (
            x[:, :, None]
            .expand(batch_size, self.n_kv_head, self.n_rep, seq_len, self.head_dim)
            .reshape(batch_size, self.n_head, seq_len, self.head_dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[Dict[str, torch.Tensor]] = None,
        *,
        observe_qk: Optional[QKObserver] = None,
    ) -> torch.Tensor:
        """Attend over ``x`` and, when ``cache`` is given, everything cached before it."""
        batch_size, seq_len, _ = x.shape

        # (batch, heads, seq, head_dim): RoPE needs the sequence axis second to last.
        q = self.q_proj(x).view(batch_size, seq_len, self.n_head, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_kv_head, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_kv_head, self.head_dim)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        past_len = cache["k"].shape[2] if cache else 0
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q = self.rope(q, offset=past_len)
        k = self.rope(k, offset=past_len)
        if observe_qk is not None:
            # Training-only auxiliary losses see the actual rotated, grouped
            # projections. Do not persist activations on the module.
            if cache is not None:
                raise ValueError("Observing attention requires an uncached sequence")
            observe_qk(q, k)
        if self.record_scores and self.training:
            self._record_largest_scores(q, k)

        if cache is not None:
            if past_len:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v

        dropout_p = self.attn_dropout if self.training else 0.0
        if past_len and seq_len == 1:
            # One new token may attend to every cached position, so no mask is
            # needed. Treat the query heads of each group as separate queries
            # over that group's keys: the cache is read in place, never expanded.
            grouped_q = q.reshape(batch_size, self.n_kv_head, self.n_rep, self.head_dim)
            out = F.scaled_dot_product_attention(grouped_q, k, v, dropout_p=dropout_p)
            return self.o_proj(out.reshape(batch_size, 1, self.n_embd))

        k, v = self._expand_kv(k), self._expand_kv(v)
        if past_len == 0:
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, is_causal=True
            )
        else:
            allowed = torch.ones(
                seq_len, past_len + seq_len, dtype=torch.bool, device=x.device
            ).tril(diagonal=past_len)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=allowed, dropout_p=dropout_p
            )

        out = out.transpose(1, 2).reshape(batch_size, seq_len, self.n_embd)
        return self.o_proj(out)

    @torch.no_grad()
    def _record_largest_scores(self, q: torch.Tensor, k: torch.Tensor) -> None:
        """Measure each query head's largest score on the batch's first sequence."""
        length = min(q.shape[2], SCORE_SAMPLE)
        queries = q[:1, :, :length].float()
        keys = self._expand_kv(k[:1, :, :length]).float()
        scores = queries @ keys.transpose(-1, -2) / math.sqrt(self.head_dim)
        allowed = torch.ones(length, length, dtype=torch.bool, device=q.device).tril()
        self.largest_score.copy_(
            scores.masked_fill(~allowed, 0.0).abs().amax(dim=(0, 2, 3))
        )

    @torch.no_grad()
    def clip_scores(self, max_score: float) -> None:
        """Scale down the queries and keys of heads whose scores exceed ``max_score``.

        A head whose largest recorded score is ``s > max_score`` has its query
        and key projections each multiplied by ``sqrt(max_score / s)``, which
        brings that score back to ``max_score`` and changes nothing else about
        what the head attends to. Key/value heads are shared, so one takes the
        factor of the query head in its group that needs the most.
        """
        shrink = (max_score / self.largest_score.clamp_min(1e-12)).clamp(max=1.0)
        if not bool((shrink < 1.0).any()):
            return
        per_query = shrink.sqrt().repeat_interleave(self.head_dim)
        per_key = shrink.view(self.n_kv_head, self.n_rep).amin(dim=1).sqrt()
        per_key = per_key.repeat_interleave(self.head_dim)
        for projection, factor in ((self.q_proj, per_query), (self.k_proj, per_key)):
            projection.weight.mul_(factor[:, None])
            if projection.bias is not None:
                projection.bias.mul_(factor)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network: ``down(silu(gate(x)) * up(x))``.

    Args:
        config: Model configuration (``ffn_dim`` is the hidden size)
    """

    def __init__(self, config: Any) -> None:
        super().__init__()

        self.gate_proj = nn.Linear(config.n_embd, config.ffn_dim, bias=False)
        self.up_proj = nn.Linear(config.n_embd, config.ffn_dim, bias=False)
        self.down_proj = nn.Linear(config.ffn_dim, config.n_embd, bias=False)
        self.down_proj._is_residual_projection = True  # type: ignore[assignment]

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through SwiGLU."""
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class MixtureOfExperts(nn.Module):
    """Feed-forward layer made of top-k routed SwiGLU experts.

    Every token is sent to ``top_k_experts`` of ``num_experts`` experts, so total
    parameters grow with the expert count while compute per token does not. This
    is what makes the largest rungs of the scale ladder affordable to run.

    Args:
        config: Model configuration
    """

    def __init__(self, config: Any) -> None:
        super().__init__()

        self.num_experts = config.num_experts
        self.top_k = config.top_k_experts
        self.aux_loss_weight = config.load_balancing_loss_weight

        self.router = nn.Linear(config.n_embd, self.num_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(config) for _ in range(self.num_experts)])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Route tokens to experts; returns (output, load-balancing loss)."""
        batch_size, seq_len, n_embd = x.shape
        tokens = x.reshape(-1, n_embd)

        router_probs = F.softmax(self.router(tokens).float(), dim=-1)
        top_probs, top_experts = router_probs.topk(self.top_k, dim=-1)
        gates = top_probs / top_probs.sum(dim=-1, keepdim=True)

        output = torch.zeros_like(tokens)
        for expert_idx, expert in enumerate(self.experts):
            token_idx, slot = (top_experts == expert_idx).nonzero(as_tuple=True)
            if token_idx.numel() == 0:
                continue
            expert_out = expert(tokens[token_idx])
            weighted = expert_out * gates[token_idx, slot].unsqueeze(-1)
            output.index_add_(0, token_idx, weighted.to(output.dtype))

        # Switch Transformer load-balancing loss: num_experts * sum(f_e * p_e),
        # where f_e is the share of routing slots expert e received and p_e its
        # mean router probability. It is 1 when routing is uniform.
        slot_share = (
            torch.bincount(top_experts.flatten(), minlength=self.num_experts).to(
                router_probs.dtype
            )
            / top_experts.numel()
        )
        balance = self.num_experts * (slot_share * router_probs.mean(dim=0)).sum()

        return (
            output.view(batch_size, seq_len, n_embd),
            self.aux_loss_weight * balance,
        )


class TransformerBlock(nn.Module):
    """Pre-norm transformer block: attention then feed-forward, each residual.

    Args:
        config: Model configuration
        rope: Position table to share with other layers (created if omitted)
    """

    def __init__(
        self, config: Any, rope: Optional[RotaryPositionalEmbedding] = None
    ) -> None:
        super().__init__()

        self.attention = GroupedQueryAttention(config, rope)
        self.use_moe = config.use_moe
        self.feed_forward = MixtureOfExperts(config) if self.use_moe else SwiGLU(config)

        self.attention_norm = RMSNorm(config.n_embd)
        self.ffn_norm = RMSNorm(config.n_embd)

    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[Dict[str, torch.Tensor]] = None,
        *,
        observe_qk: Optional[QKObserver] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Returns (hidden states, auxiliary loss or None)."""
        x = x + self.attention(self.attention_norm(x), cache, observe_qk=observe_qk)

        ffn_input = self.ffn_norm(x)
        if self.use_moe:
            ffn_output, aux_loss = self.feed_forward(ffn_input)
            return x + ffn_output, aux_loss
        return x + self.feed_forward(ffn_input), None


def gradient_of(leaf: torch.Tensor) -> torch.Tensor:
    """The gradient a backward pass left on ``leaf``."""
    gradient = leaf.grad
    assert gradient is not None  # only asked of tensors the loss depends on
    return gradient


def init_linear(module: nn.Linear, n_layer: int) -> None:
    """Initialise a linear layer of a transformer with ``n_layer`` blocks.

    Weights use std 0.02, capped at 1/sqrt(fan_in) so very wide layers stay
    variance preserving. Projections that write into the residual stream are
    scaled down by sqrt(2 * n_layer) so the stream's variance does not grow
    with depth.
    """
    std = min(0.02, module.in_features**-0.5)
    if getattr(module, "_is_residual_projection", False):
        std /= math.sqrt(2 * n_layer)
    nn.init.normal_(module.weight, mean=0.0, std=std)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


def init_embedding(module: nn.Embedding) -> None:
    """Initialise an embedding table (std 0.02, capped at 1/sqrt(dim))."""
    nn.init.normal_(module.weight, mean=0.0, std=min(0.02, module.embedding_dim**-0.5))


class GPTLanguageModel(VersionedModule):
    """Decoder-only language model.

    Args:
        config: Model configuration
    """

    def __init__(self, config: Any) -> None:
        super().__init__()

        self.config = config
        self.vocab_size = config.vocab_size

        self.token_embedding = nn.Embedding(self.vocab_size, config.n_embd)
        self.rope = RotaryPositionalEmbedding(
            config.n_embd // config.n_head, config.block_size, config.rope_base
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(config, self.rope) for _ in range(config.n_layer)]
        )
        self.norm = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, self.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

        logger.info(f"Model initialized with {self._count_parameters():,} parameters")

    def _init_weights(self, module: nn.Module) -> None:
        """Initialise one submodule."""
        if module is self.lm_head and self.config.tie_embeddings:
            # Tied to the token embedding, which owns the initialisation.
            return
        if isinstance(module, nn.Linear):
            init_linear(module, self.config.n_layer)
        elif isinstance(module, nn.Embedding):
            init_embedding(module)

    def _count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def attention_layers(self) -> List[GroupedQueryAttention]:
        """The attention layer of every block."""
        return [m for m in self.modules() if isinstance(m, GroupedQueryAttention)]

    def record_attention_scores(self) -> None:
        """From now on, keep each head's largest attention score while training."""
        for layer in self.attention_layers():
            layer.record_scores = True

    def largest_attention_score(self) -> float:
        """The largest attention score recorded in the last training batch."""
        layers = self.attention_layers()
        return max(float(layer.largest_score.max()) for layer in layers)

    def clip_attention_scores(self, max_score: float) -> None:
        """Bring every head's attention scores back under ``max_score``.

        Without QK-norm nothing bounds the scores, and an optimizer that takes
        steps of a fixed size, as Muon does, grows them until attention
        saturates and training breaks down.
        """
        for layer in self.attention_layers():
            layer.clip_scores(max_score)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        label_smoothing: float = 0.0,
        return_logits: bool = True,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Forward pass.

        Args:
            idx: Token ids of shape (batch, seq)
            targets: Next-token ids of shape (batch, seq); enables the loss.
                Positions whose target is ``IGNORE_INDEX`` carry no loss.
            kv_cache: One dict per layer, as built by ``generate``. When given,
                ``idx`` holds only the tokens that are not in the cache yet.
            label_smoothing: Label smoothing applied to the cross-entropy loss
            return_logits: Pass False when only the loss is needed (training).
                The loss is then computed a chunk of positions at a time and the
                logits for the whole batch are never held in memory.

        Returns:
            (logits, loss). The loss includes the expert load-balancing term
            when the model uses a mixture of experts. ``logits`` is None when
            ``return_logits`` is False.
        """
        hidden, aux_loss = self._hidden_states(idx, kv_cache)

        logits = loss = None
        if targets is not None and not return_logits:
            loss = self._chunked_loss(hidden, targets, label_smoothing)
        else:
            logits = self.lm_head(hidden)
            if targets is not None:
                loss = F.cross_entropy(
                    logits.float().view(-1, logits.size(-1)),
                    targets.reshape(-1),
                    label_smoothing=label_smoothing,
                )
        if loss is not None and aux_loss is not None:
            loss = loss + aux_loss

        return logits, loss

    def _chunk_loss_sum(
        self, hidden: torch.Tensor, targets: torch.Tensor, label_smoothing: float
    ) -> torch.Tensor:
        """Summed cross-entropy of one chunk of positions."""
        return F.cross_entropy(
            self.lm_head(hidden).float(),
            targets,
            label_smoothing=label_smoothing,
            reduction="sum",
        )

    def _chunked_loss(
        self, hidden: torch.Tensor, targets: torch.Tensor, label_smoothing: float
    ) -> torch.Tensor:
        """Mean cross-entropy without materialising all logits at once.

        Each chunk is checkpointed: its logits are freed right after the
        forward pass and recomputed when the chunk is back-propagated, so peak
        memory is one chunk of logits in both directions. The cost is running
        the output projection twice.
        """
        hidden = hidden.reshape(-1, hidden.size(-1))
        targets = targets.reshape(-1)
        chunk_tokens = max(1, LOSS_CHUNK_ELEMENTS // self.vocab_size)

        total = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, hidden.size(0), chunk_tokens):
            chunk = slice(start, start + chunk_tokens)
            if torch.is_grad_enabled():
                total = total + checkpoint(
                    self._chunk_loss_sum,
                    hidden[chunk],
                    targets[chunk],
                    label_smoothing,
                    use_reentrant=False,
                )
            else:
                total = total + self._chunk_loss_sum(
                    hidden[chunk], targets[chunk], label_smoothing
                )
        return total / (targets != IGNORE_INDEX).sum()

    def _hidden_states(
        self, idx: torch.Tensor, kv_cache: Optional[KVCache] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Final normalised hidden states and the summed auxiliary loss."""
        seq_len = idx.shape[1]
        if seq_len > self.config.block_size:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds block_size ({self.config.block_size})"
            )

        x = self.token_embedding(idx)

        use_checkpointing = (
            self.config.gradient_checkpointing and self.training and kv_cache is None
        )
        aux_loss: Optional[torch.Tensor] = None
        for layer_idx, block in enumerate(self.blocks):
            if use_checkpointing:
                x, block_aux = checkpoint(block, x, use_reentrant=False)
            else:
                x, block_aux = block(
                    x, None if kv_cache is None else kv_cache[layer_idx]
                )
            if block_aux is not None:
                aux_loss = block_aux if aux_loss is None else aux_loss + block_aux

        return self.norm(x), aux_loss

    def backward_by_block(
        self,
        batches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        update: Callable[[nn.Module], None],
        label_smoothing: float = 0.0,
        first_block: int = 0,
    ) -> torch.Tensor:
        """Back-propagate the batches of one update a block at a time.

        Back-propagating through the whole model leaves a gradient for every
        weight: as much memory again as the model. Here the forward pass keeps
        only what each block was given. The backward pass then runs one block
        a second time, sets its gradients and calls ``update(block)``, which is
        expected to apply and clear them before the block below gets its turn.
        The gradients are the ones ``forward`` and ``loss.backward()`` give; the
        price is that every block runs twice.

        Args:
            batches: (token ids, next-token ids) pairs. The loss is their mean,
                as it is when gradients are accumulated over them.
            update: Called with each block once its gradients are complete,
                last block first. A block whose parameters need no gradients
                only passes the gradient on, and is handed over all the same.
            label_smoothing: Label smoothing applied to the cross-entropy loss
            first_block: Where the backward pass stops. The blocks below it
                get no gradients, and the embedding only that of the output
                projection it is tied to. For training with those blocks
                frozen.

        Returns:
            The loss. The gradients of the embedding and the final norm are
            left for the caller, with any that ``update`` did not clear. When
            the loss is not finite, no block has been handed to ``update``.
        """
        if self.config.dropout > 0:
            raise ValueError(
                "A backward pass by block runs every block twice, and dropout "
                "would not drop the same activations both times. Set dropout to 0."
            )
        share = 1.0 / len(batches)

        with torch.no_grad():
            kept = []
            for idx, _ in batches:
                x = self.token_embedding(idx)
                states = []
                for position, block in enumerate(self.blocks):
                    if position >= first_block:
                        states.append(x)
                    x = block(x)[0]
                states.append(x)
                kept.append(states)

        loss = torch.zeros((), device=batches[0][0].device)
        upstream: List[torch.Tensor] = []
        for (_, targets), states in zip(batches, kept, strict=True):
            hidden = states.pop().requires_grad_()
            batch_loss = share * self._chunked_loss(
                self.norm(hidden), targets, label_smoothing
            )
            batch_loss.backward()
            upstream.append(gradient_of(hidden))
            loss += batch_loss.detach()
        if not torch.isfinite(loss):
            return loss

        for block in reversed(self.blocks[first_block:]):
            for position, states in enumerate(kept):
                given = states.pop().requires_grad_()
                out, aux_loss = block(given)
                if aux_loss is None:
                    out.backward(upstream[position])
                else:
                    torch.autograd.backward(
                        [out, aux_loss],
                        [upstream[position], aux_loss.new_tensor(share)],
                    )
                    loss += share * aux_loss.detach()
                upstream[position] = gradient_of(given)
            update(block)

        if first_block == 0:
            for (idx, _), gradient in zip(batches, upstream, strict=True):
                self.token_embedding(idx).backward(gradient)
        return loss

    def generate(
        self,
        idx: Union[torch.Tensor, List[List[int]]],
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        use_cache: bool = True,
        logits_processor: Optional[
            Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        ] = None,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Sample ``max_new_tokens`` tokens after ``idx``.

        With ``use_cache`` each step only runs the newest token through the
        model. Once the sequence outgrows ``block_size`` the window has to slide,
        which invalidates cached positions, so generation falls back to
        recomputing the last ``block_size`` tokens per step. Only the last
        position is projected onto the vocabulary.

        ``logits_processor(idx, logits)`` may rewrite the next-token logits
        before sampling, for example to forbid tokens. Generation stops early
        once every sequence has just produced ``eos_token_id``.
        """
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")

        if not isinstance(idx, torch.Tensor):
            idx = torch.tensor(
                idx, dtype=torch.long, device=next(self.parameters()).device
            )
        if idx.dim() == 1:
            idx = idx.unsqueeze(0)

        block_size = self.config.block_size
        kv_cache: Optional[KVCache] = None

        self.eval()
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                if not use_cache or idx.size(1) > block_size:
                    hidden, _ = self._hidden_states(idx[:, -block_size:])
                elif kv_cache is None:
                    kv_cache = [{} for _ in self.blocks]
                    hidden, _ = self._hidden_states(idx, kv_cache)
                else:
                    hidden, _ = self._hidden_states(idx[:, -1:], kv_cache)
                logits = self.lm_head(hidden[:, -1, :]).float()
                if logits_processor is not None:
                    logits = logits_processor(idx, logits)
                logits = logits / temperature

                if top_k is not None:
                    top_k = min(top_k, logits.size(-1))
                    top_logits, _ = torch.topk(logits, top_k)
                    logits[logits < top_logits[:, [-1]]] = float("-inf")

                if top_p is not None:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(
                        F.softmax(sorted_logits, dim=-1), dim=-1
                    )

                    # Remove tokens with cumulative probability above the threshold
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[
                        ..., :-1
                    ].clone()
                    sorted_indices_to_remove[..., 0] = 0

                    indices_to_remove = sorted_indices_to_remove.scatter(
                        1, sorted_indices, sorted_indices_to_remove
                    )
                    logits[indices_to_remove] = float("-inf")

                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                idx = torch.cat([idx, next_token], dim=1)
                if eos_token_id is not None and bool(
                    (next_token == eos_token_id).all()
                ):
                    break

        return idx
