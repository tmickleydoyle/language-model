"""Model configuration.

``Config`` describes the shape of a model and where it runs. It holds nothing
about how a model is trained: the trainer has its own ``TrainConfig``.

``SCALE_LADDER`` and ``Config.scale_preset`` give the model shapes from 2M to 2T
parameters.
"""

from dataclasses import dataclass, fields
from typing import Any, Dict, Optional

import torch

# Model shapes from ~2M to ~2T parameters. Head dimension is 32 at the bottom
# and 128 at the top, key/value heads are a quarter of the query heads (a third
# at 20M), and the feed-forward width stays near 8/3 * n_embd until experts
# take over.
SCALE_LADDER: Dict[str, Dict[str, Any]] = {
    "2M": dict(n_embd=128, n_head=4, n_layer=4, vocab_size=8192, block_size=512),
    "20M": dict(
        n_embd=384, n_head=6, n_kv_head=2, n_layer=9, vocab_size=16000, block_size=512
    ),
    "200M": dict(n_embd=1024, n_head=16, n_layer=16, vocab_size=32000, block_size=2048),
    "2B": dict(n_embd=2304, n_head=36, n_layer=32, vocab_size=64000, block_size=4096),
    # The largest rung that fits a 16 GB laptop once it is quantised to 4 bits
    "7B": dict(n_embd=4096, n_head=32, n_layer=38, vocab_size=64000, block_size=8192),
    "20B": dict(n_embd=5120, n_head=40, n_layer=70, vocab_size=128000, block_size=8192),
    "200B": dict(
        n_embd=6144,
        n_head=48,
        n_layer=64,
        vocab_size=128000,
        block_size=16384,
        use_moe=True,
        num_experts=32,
        top_k_experts=2,
        ffn_dim=5120,
    ),
    "2T": dict(
        n_embd=8192,
        n_head=64,
        n_layer=96,
        vocab_size=200000,
        block_size=32768,
        use_moe=True,
        num_experts=128,
        top_k_experts=8,
        ffn_dim=6528,
    ),
}


@dataclass
class Config:
    """The shape of a model and the device it runs on.

    Unknown fields are rejected, both at construction and on assignment, so a
    misspelled name fails loudly instead of training a different model.

    Attributes:
        n_embd: Width of the residual stream
        n_head: Number of query heads (n_embd // n_head must be even, for RoPE)
        n_layer: Number of transformer blocks
        block_size: Longest sequence the model accepts
        dropout: Dropout rate
        n_kv_head: Key/value heads shared across the query heads
            (n_head // 4 if None)
        qk_norm: Normalise queries and keys before they are compared. Without
            it the model is exactly a Llama, so its weights run in llama.cpp,
            Ollama and MLX (see scripts/export_llama.py)
        qkv_bias: Give the query, key and value projections a bias. Models
            trained here have none; a pretrained model may (see
            scripts/import_hf_model.py)
        rope_base: Base of the rotary frequencies. A longer context wants a
            larger one; a pretrained model comes with its own
        tie_embeddings: Use the embedding table as the output projection as
            well. Models trained here do; a larger published model may have
            a table for each
        ffn_dim: SwiGLU hidden size, per expert when use_moe
            (8/3 * n_embd rounded up to a multiple of 64 if None)
        use_moe: Replace each feed-forward layer with a mixture of experts
        num_experts: Experts per layer
        top_k_experts: Experts each token is routed through
        load_balancing_loss_weight: Weight of the loss that keeps the experts
            evenly used
        gradient_checkpointing: Recompute block activations during the backward
            pass to save memory
        vocab_size: Number of tokens
        device: 'cuda', 'mps' or 'cpu' (auto-detected if None or 'auto')
        seed: Seed used by ``seed_everything``
    """

    n_embd: int = 768
    n_head: int = 12
    n_layer: int = 12
    block_size: int = 2048
    dropout: float = 0.1
    # None in the three fields below means "derive it"; __init__ always
    # replaces it, so they are typed as what they hold afterwards.
    n_kv_head: int = None  # type: ignore[assignment]
    qk_norm: bool = True
    qkv_bias: bool = False
    rope_base: float = 10000.0
    tie_embeddings: bool = True
    ffn_dim: int = None  # type: ignore[assignment]

    use_moe: bool = False
    num_experts: int = 8
    top_k_experts: int = 2
    load_balancing_loss_weight: float = 0.01

    gradient_checkpointing: bool = False

    vocab_size: int = 50257

    device: str = None  # type: ignore[assignment]
    seed: int = 1337

    def __init__(self, **kwargs: Any) -> None:
        """Initialize Config; every keyword must be a declared field."""
        unknown = sorted(set(kwargs) - set(self.__dataclass_fields__))
        if unknown:
            raise TypeError(
                f"Unknown Config field(s): {unknown}. Config holds the model "
                "shape only. A config saved before architecture version 2 "
                "carries fields that no longer exist; its checkpoint is "
                "incompatible and has to be retrained."
            )

        for field_name, field_obj in self.__dataclass_fields__.items():
            setattr(self, field_name, kwargs.get(field_name, field_obj.default))

        self._set_device()
        self._set_derived_defaults()
        self._validate_config()

    def __setattr__(self, name: str, value: Any) -> None:
        """Reject assignments to names that are not fields.

        A misspelled field would otherwise be stored and ignored, and the run
        would silently train a different model than the one intended.
        """
        if name not in self.__dataclass_fields__:
            raise AttributeError(f"Config has no field '{name}'")
        super().__setattr__(name, value)

    def _set_derived_defaults(self) -> None:
        """Fill in fields that default to a function of other fields."""
        if self.n_kv_head is None:
            self.n_kv_head = max(1, self.n_head // 4)

        if self.ffn_dim is None:
            self.ffn_dim = -(-(8 * self.n_embd // 3) // 64) * 64

    def _set_device(self) -> None:
        """Set device if not specified or if auto."""
        if self.device is None or self.device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"

    def seed_everything(self) -> None:
        """Seed the global RNGs. Entry points call this once, explicitly."""
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)

    def _validate_config(self) -> None:
        """Check that the fields describe a model that can be built."""
        for name in ("vocab_size", "n_embd", "n_head", "n_layer", "block_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

        if self.dropout < 0 or self.dropout > 1:
            raise ValueError("dropout must be between 0 and 1")

        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        if self.n_kv_head <= 0 or self.n_head % self.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")

        if self.head_dim % 2 != 0:
            raise ValueError("n_embd // n_head must be even (required by RoPE)")

        if self.ffn_dim <= 0:
            raise ValueError("ffn_dim must be positive")

        if self.use_moe and not 1 <= self.top_k_experts <= self.num_experts:
            raise ValueError("top_k_experts must be between 1 and num_experts")

    @property
    def head_dim(self) -> int:
        """Dimension of one attention head."""
        return self.n_embd // self.n_head

    def to_dict(self) -> Dict[str, Any]:
        """The fields as a dictionary, as stored in checkpoints."""
        return {field.name: getattr(self, field.name) for field in fields(self)}

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """Rebuild a config from ``to_dict`` output."""
        return cls(**config_dict)

    def parameter_count(self) -> Dict[str, int]:
        """Count model parameters from the config alone, without building it.

        Returns:
            total: all parameters
            active: parameters a single token passes through (differs from
                total only with a mixture of experts)
            embedding: the token embedding table. The output projection is
                the same table, or as large again when it is not tied to it
        """
        d, head_dim = self.n_embd, self.head_dim
        embedding = self.vocab_size * d
        attention = 2 * d * d + 2 * d * self.n_kv_head * head_dim
        if self.qk_norm:
            attention += 2 * head_dim
        if self.qkv_bias:
            attention += d + 2 * self.n_kv_head * head_dim
        norms = 2 * d
        expert = 3 * d * self.ffn_dim
        if self.use_moe:
            router = self.num_experts * d
            ffn_total = self.num_experts * expert + router
            ffn_active = self.top_k_experts * expert + router
        else:
            ffn_total = ffn_active = expert
        tables = embedding if self.tie_embeddings else 2 * embedding
        return {
            "total": tables + self.n_layer * (attention + norms + ffn_total) + d,
            "active": tables + self.n_layer * (attention + norms + ffn_active) + d,
            "embedding": embedding,
        }

    @classmethod
    def scale_preset(cls, name: str, device: Optional[str] = None) -> "Config":
        """Create the model configuration for one rung of the scale ladder.

        The block is identical at every rung; width grows at each one and
        depth, context and vocabulary mostly grow with it. The two largest rungs
        are mixtures of experts: their total size is the name, but a token only
        passes through ``top_k_experts`` experts per layer (see
        ``parameter_count``).

        Args:
            name: One of SCALE_LADDER's keys ("2M" ... "2T")
            device: Device override (auto-detected if None)
        """
        if name not in SCALE_LADDER:
            raise ValueError(
                f"Unknown scale '{name}', expected one of {list(SCALE_LADDER)}"
            )
        return cls(dropout=0.0, device=device, **SCALE_LADDER[name])

    @classmethod
    def autocomplete_preset(cls, device: Optional[str] = None) -> "Config":
        """The prompt-autocomplete model (~19M parameters).

        384 wide, 8 layers, a 16K vocabulary and a 512-token context: small
        enough to run in a browser.

        Args:
            device: Device override (auto-detected if None)
        """
        return cls(
            n_embd=384,
            n_head=6,
            n_layer=8,
            block_size=512,
            dropout=0.0,
            n_kv_head=2,
            vocab_size=16000,
            device=device,
            seed=42,
        )
