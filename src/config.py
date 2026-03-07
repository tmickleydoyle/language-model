"""Configuration module for the GPT language model.

This module provides the Config class that centralizes all hyperparameters,
system settings, and logging configuration for the model training and inference.

The Config class uses dataclasses for better maintainability and type safety,
with comprehensive validation and automatic device detection.
"""

import logging
import os
from dataclasses import dataclass, fields
from typing import Any, Dict, Optional

import torch


def setup_logging(
    level: str = "INFO", log_file: Optional[str] = None
) -> logging.Logger:
    """Set up logging configuration with proper error handling.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional file path to save logs

    Returns:
        Configured logger instance

    Raises:
        ValueError: If level is invalid
    """
    # Validate logging level
    level_upper = level.upper()
    if not hasattr(logging, level_upper):
        raise ValueError(f"Invalid log level: {level}")

    # Get the root logger
    logger = logging.getLogger()

    # Clear existing handlers to avoid duplication
    logger.handlers.clear()

    # Set logging level
    logger.setLevel(getattr(logging, level_upper))

    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler if specified
    if log_file:
        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError as e:
            logger.warning(f"Failed to create file handler for {log_file}: {e}")

    return logger


logger = logging.getLogger(__name__)


@dataclass
class Config:
    """Centralized configuration class for all model variants and training settings.

    This class uses dataclasses for better maintainability and type safety.
    All hyperparameters are documented with their purpose and typical ranges.

    Model Architecture:
        n_embd: Embedding dimension (typical: 256-1024)
        n_head: Number of attention heads (typical: 4-16)
        n_layer: Number of transformer blocks (typical: 4-12)
        block_size: Maximum context length (typical: 128-2048)
        dropout: Dropout rate for regularization (typical: 0.0-0.2)

    Training:
        batch_size: Number of sequences processed in parallel
        max_iters: Maximum training iterations
        max_epochs: Maximum training epochs
        learning_rate: Adam optimizer learning rate
        weight_decay: L2 regularization weight decay
        eval_interval: Steps between evaluations
        eval_iters: Number of evaluation iterations
        save_interval: Steps between model saves
        max_batches_per_epoch: Maximum batches to process per epoch

    Generation:
        default_max_tokens: Default maximum tokens for text generation
        default_temperature: Default temperature for text generation
        default_top_k: Default top-k sampling value

    Data:
        vocab_size: BPE vocabulary size

    System:
        device: Computation device ('cuda', 'mps', or 'cpu')
        seed: Random seed for reproducibility
        fp16: Whether to use mixed precision training

    Logging:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional file path to save logs
    """

    # Model architecture hyperparameters (modern defaults)
    n_embd: int = 768
    n_head: int = 12
    n_layer: int = 12
    block_size: int = 2048
    dropout: float = 0.1

    # Modern architecture components
    attention_type: str = "gqa"  # Options: 'gqa', 'mla', 'swa', 'hybrid'
    position_encoding_type: str = "rope"  # Options: 'rope', 'cope'
    ffn_type: str = "xswiglu"  # Options: 'xswiglu', 'swiglu'
    deltanet_ratio: int = 3  # DeltaNet:GQA ratio for hybrid attention
    use_moe: bool = False

    # Advanced attention settings
    n_kv_head: Optional[int] = None  # Auto-calculated if None
    sliding_window_size: int = 4096

    # MoE settings
    num_experts: int = 8
    top_k_experts: int = 2
    expert_capacity_factor: float = 1.0
    expert_hidden_factor: float = 0.5
    load_balancing_loss_weight: float = 0.01

    # Position encoding settings
    kv_latent_dim: Optional[int] = None  # Auto-calculated for MLA
    v_head_dim: Optional[int] = None  # Auto-calculated for MLA

    # Training hyperparameters
    batch_size: int = 64
    max_iters: int = 100000
    max_epochs: int = 100
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    use_scheduler: bool = False  # Enable learning rate scheduling
    warmup_epochs: int = 5  # Warmup epochs for LR scheduler
    eval_interval: int = 100
    eval_iters: int = 100
    save_interval: int = 100
    max_batches_per_epoch: int = 100

    # Recursive reasoning parameters
    use_recursive: bool = False  # Enable recursive latent reasoning
    recursion_depth: int = 3  # Number of recursion iterations (T)
    latent_steps: int = 6  # Number of latent reasoning steps per recursion (n)
    max_supervision_steps: int = 5  # Maximum supervision steps during training
    early_stop_threshold: float = 0.5  # Confidence threshold for early stopping
    confidence_loss_weight: float = 0.1  # Weight for confidence calibration loss

    # Fine-tuning specific parameters
    grad_clip: float = 1.0
    scheduler_type: str = "cosine"

    # Generation parameters
    default_max_tokens: int = 100
    default_temperature: float = 1.0
    default_top_k: Optional[int] = None

    # Data parameters
    vocab_size: int = 50257

    # System configuration
    device: Optional[str] = None
    seed: int = 1337
    fp16: bool = False

    # Logging configuration
    log_level: str = "INFO"
    log_file: Optional[str] = None

    def __init__(self, **kwargs: Any) -> None:
        """Initialize Config with backward compatibility."""
        # Handle backward compatibility for parameter names
        processed_kwargs = kwargs.copy()

        # Apply dataclass __init__ with processed kwargs
        self._dataclass_init(**processed_kwargs)

    def _dataclass_init(self, **kwargs: Any) -> None:
        """Apply dataclass initialization logic."""
        for field_name, field_obj in self.__dataclass_fields__.items():
            if field_name in kwargs:
                setattr(self, field_name, kwargs[field_name])
            else:
                # Use default value
                setattr(self, field_name, field_obj.default)

        # Call post_init manually since we're overriding __init__
        self.__post_init__()

    def __post_init__(self) -> None:
        """Initialize derived and device-dependent settings."""
        self._set_device()
        self._setup_logging()
        self._set_modern_defaults()
        self._validate_config()
        self._set_random_seed()

        logger.info(f"Config initialized with device: {self.device}")

    def _set_modern_defaults(self) -> None:
        """Set modern architecture defaults."""
        # Auto-calculate KV heads if not set
        if self.n_kv_head is None:
            self.n_kv_head = max(1, self.n_head // 4)

        # Auto-calculate MLA dimensions if not set
        if self.kv_latent_dim is None:
            self.kv_latent_dim = max(64, self.n_embd // 8)

        if self.v_head_dim is None:
            # Protect against division by zero
            if self.n_head > 0:
                self.v_head_dim = max(32, (self.n_embd // self.n_head) // 2)
            else:
                self.v_head_dim = 32  # Fallback default

    def _set_device(self) -> None:
        """Set device if not specified or if auto."""
        if self.device is None or self.device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"

    def _setup_logging(self) -> None:
        """Setup logging with centralized configuration."""
        setup_logging(level=self.log_level, log_file=self.log_file)

    def _set_random_seed(self) -> None:
        """Set random seed for reproducibility."""
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)
            torch.cuda.manual_seed_all(self.seed)

    def _validate_config(self) -> None:
        """Validate configuration parameters with comprehensive checks."""
        # Validation with specific error messages
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.n_embd <= 0:
            raise ValueError("n_embd must be positive")
        if self.n_head <= 0:
            raise ValueError("n_head must be positive")
        if self.n_layer <= 0:
            raise ValueError("n_layer must be positive")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.max_iters <= 0:
            raise ValueError("max_iters must be positive")
        if self.eval_interval <= 0:
            raise ValueError("eval_interval must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if self.max_batches_per_epoch <= 0:
            raise ValueError("max_batches_per_epoch must be positive")
        if self.default_max_tokens <= 0:
            raise ValueError("default_max_tokens must be positive")
        if self.default_temperature <= 0:
            raise ValueError("default_temperature must be positive")

        # Special validation cases
        if self.dropout < 0 or self.dropout > 1:
            raise ValueError("dropout must be between 0 and 1")

        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        # Validate ffn_type
        if self.ffn_type not in {"xswiglu", "swiglu"}:
            raise ValueError(
                f"ffn_type must be 'xswiglu' or 'swiglu', got '{self.ffn_type}'"
            )

        # Validate deltanet_ratio
        if self.deltanet_ratio < 1:
            raise ValueError(f"deltanet_ratio must be >= 1, got {self.deltanet_ratio}")

        # Validate log level
        if not hasattr(logging, self.log_level.upper()):
            raise ValueError(f"Invalid log level: {self.log_level}")

    @property
    def head_dim(self) -> int:
        """Calculate dimension per attention head."""
        return self.n_embd // self.n_head

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for serialization."""
        result = {}
        for field in fields(self):
            value = getattr(self, field.name)
            result[field.name] = value
        # Add computed properties that tests expect
        result["head_dim"] = self.head_dim
        return result

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "Config":
        """Create config from dictionary with auto-adjustment."""
        # Remove computed properties that shouldn't be passed to constructor
        config_dict = config_dict.copy()
        config_dict.pop("head_dim", None)

        # Auto-adjust n_head if needed for compatibility
        if "n_embd" in config_dict and "n_head" not in config_dict:
            config_dict["n_head"] = cls._find_compatible_n_head(config_dict["n_embd"])

        return cls(**config_dict)

    @staticmethod
    def _find_compatible_n_head(n_embd: int) -> int:
        """Find a compatible n_head value for the given n_embd."""
        default_n_head = 6

        # Check if default works
        if n_embd % default_n_head == 0:
            return default_n_head

        # Common compatible values for specific embedding dimensions
        common_configs = {
            512: 8,
            768: 12,
            1024: 16,
        }

        if n_embd in common_configs:
            return common_configs[n_embd]

        # Find the best divisor
        for head_count in [8, 4, 12, 16]:
            if n_embd % head_count == 0:
                return head_count

        return default_n_head  # Fallback

    def save(self, file_path: str) -> None:
        """Save config to JSON file."""
        from .utils.helpers import save_config_to_json

        save_config_to_json(self, file_path)

    @classmethod
    def load(cls, file_path: str) -> "Config":
        """Load config from JSON file."""
        from .utils.helpers import load_config_from_json

        config_instance = load_config_from_json(file_path)
        return config_instance

    def get_device(self) -> str:
        """Get the configured device."""
        return self.device or "cpu"

    @classmethod
    def small_model_preset(
        cls,
        vocab_size: int = 6000,
        block_size: int = 256,
        device: Optional[str] = None,
    ) -> "Config":
        """Create a small model configuration optimized for limited data.

        This configuration creates a ~15-20M parameter model that can learn
        effectively from 5-50MB of training data. Designed for:
        - Apple Silicon Macs (MPS)
        - Limited training data (1-15M tokens)
        - Domain-specific training (code, docs, etc.)

        Args:
            vocab_size: Vocabulary size (4000-8000 recommended for small data)
            block_size: Context window size (256-512 for small data)
            device: Device override (auto-detected if None)

        Returns:
            Config object with small model settings

        Example:
            >>> config = Config.small_model_preset(vocab_size=6000)
            >>> # Creates ~15M param model optimized for small datasets
        """
        return cls(
            # Architecture - right-sized for limited data (~15-20M params)
            n_embd=384,  # Reduced from 768 (halves embedding params)
            n_head=6,  # 6 heads, 64 dim each = 384
            n_layer=6,  # 6 layers (reduced from 12)
            block_size=block_size,  # Shorter context for efficiency
            dropout=0.2,  # Higher dropout for regularization
            # Keep modern features that help at small scale
            attention_type="gqa",  # GQA still efficient
            position_encoding_type="rope",  # RoPE for position
            use_moe=False,  # No MoE for small models (overkill)
            n_kv_head=2,  # Minimal KV heads for GQA
            # Vocabulary
            vocab_size=vocab_size,
            # Training - conservative for small data
            batch_size=32,  # Moderate batch size
            max_epochs=100,  # Allow many epochs for small data
            learning_rate=3e-4,  # Standard learning rate
            weight_decay=0.1,  # Higher regularization for small data
            use_scheduler=True,  # Use LR scheduling
            warmup_epochs=10,  # Warm up learning rate
            eval_interval=5,  # Evaluate frequently
            eval_iters=50,  # Fewer eval iterations
            save_interval=20,  # Save less frequently
            max_batches_per_epoch=200,  # Limit batches per epoch
            # Generation
            default_max_tokens=100,
            default_temperature=0.8,
            default_top_k=50,
            # System
            device=device,
            seed=42,
            fp16=False,  # MPS doesn't benefit from fp16
            # Logging
            log_level="INFO",
        )

    @classmethod
    def tiny_model_preset(
        cls,
        vocab_size: int = 4000,
        device: Optional[str] = None,
    ) -> "Config":
        """Create a tiny model for quick experiments (~5M parameters).

        Use this for rapid prototyping and testing on very small datasets.

        Args:
            vocab_size: Vocabulary size (2000-4000 for tiny data)
            device: Device override

        Returns:
            Config object with tiny model settings
        """
        return cls(
            # Tiny architecture (~5M params)
            n_embd=256,
            n_head=4,
            n_layer=4,
            block_size=128,
            dropout=0.3,  # Increased from 0.2
            # Simple architecture
            attention_type="gqa",
            position_encoding_type="rope",
            use_moe=False,
            n_kv_head=1,
            # Vocabulary
            vocab_size=vocab_size,
            # Training - stronger regularization
            batch_size=32,
            max_epochs=50,
            learning_rate=3e-4,  # Reduced from 5e-4
            weight_decay=0.2,  # Increased from 0.1
            use_scheduler=True,
            warmup_epochs=5,
            eval_interval=5,
            eval_iters=30,
            save_interval=10,
            max_batches_per_epoch=100,
            # Generation
            default_max_tokens=50,
            default_temperature=0.8,
            default_top_k=40,
            # System
            device=device,
            seed=42,
            fp16=False,
            log_level="INFO",
        )

    @classmethod
    def autocomplete_preset(
        cls,
        device: Optional[str] = None,
    ) -> "Config":
        """Create an autocomplete model configuration (~22M parameters).

        Optimized for in-browser text generation of agentic coding prompts.
        Uses a 16K vocabulary BPE tokenizer and 512 context window.
        Trained with Muon+AdamW hybrid optimizer.

        Note: ~22M params (not ~16M) due to xSwiGLU having 4 projections
        per block (gate, up, down, expand). INT8 quantized: ~22MB.

        Training data is quality-filtered (~300-500K prompts) so epochs and
        dropout are tuned for a smaller but higher-signal dataset.

        Args:
            device: Device override (auto-detected if None)

        Returns:
            Config object with autocomplete model settings
        """
        return cls(
            # Architecture (~22M params with xSwiGLU)
            n_embd=384,
            n_head=6,
            n_layer=8,
            block_size=512,
            dropout=0.15,
            # Modern features
            attention_type="gqa",
            position_encoding_type="rope",
            use_moe=False,
            n_kv_head=2,
            # Vocabulary
            vocab_size=16000,
            # Training — more epochs + stronger regularization for smaller dataset
            batch_size=32,
            max_epochs=40,
            learning_rate=3e-5,
            weight_decay=0.01,
            use_scheduler=True,
            warmup_epochs=2,
            eval_interval=5,
            eval_iters=50,
            save_interval=5,
            max_batches_per_epoch=5000,
            grad_clip=1.0,
            # Generation
            default_max_tokens=15,
            default_temperature=0.2,
            default_top_k=5,
            # System
            device=device,
            seed=42,
            fp16=False,
            log_level="INFO",
        )

    @classmethod
    def autocomplete_large_preset(
        cls,
        device: Optional[str] = None,
    ) -> "Config":
        """Create a large autocomplete model configuration (~52M parameters).

        Qwen3.5-style hybrid architecture with DeltaNet+GQA attention (3:1 ratio),
        standard SwiGLU FFN, 24K vocabulary, and 2048-token context.

        Layer layout (12 layers): [D, D, D, GQA, D, D, D, GQA, D, D, D, GQA]
        where D=GatedDeltaNet (9 layers) and GQA=GroupedQueryAttention (3 layers).

        Parameter breakdown:
          - 9 DeltaNet blocks x ~3.41M = ~30.7M
          - 3 GQA blocks x ~3.02M = ~9.1M
          - Embedding 24K x 512 = ~12.3M
          - Total: ~52M parameters

        Args:
            device: Device override (auto-detected if None)

        Returns:
            Config object with large autocomplete model settings
        """
        return cls(
            # Architecture (~52M params with hybrid DeltaNet+GQA, SwiGLU)
            n_embd=512,
            n_head=8,
            n_layer=12,
            block_size=2048,
            dropout=0.12,
            # Hybrid attention: 3:1 DeltaNet:GQA ratio
            attention_type="hybrid",
            position_encoding_type="rope",
            ffn_type="swiglu",
            deltanet_ratio=3,
            use_moe=False,
            n_kv_head=2,
            # Vocabulary
            vocab_size=24000,
            # Training — larger model + more data = lower LR, fewer epochs
            batch_size=8,
            max_epochs=15,
            learning_rate=1e-5,
            weight_decay=0.01,
            use_scheduler=True,
            warmup_epochs=2,
            eval_interval=5,
            eval_iters=50,
            save_interval=5,
            max_batches_per_epoch=15000,
            grad_clip=1.0,
            # Generation
            default_max_tokens=15,
            default_temperature=0.2,
            default_top_k=5,
            # System
            device=device,
            seed=42,
            fp16=False,
            log_level="INFO",
        )

    @classmethod
    def sft_preset(
        cls,
        device: Optional[str] = None,
    ) -> "Config":
        """Create a supervised fine-tuning configuration for coding autocomplete.

        Matches the autocomplete_large_preset architecture exactly (~54M params)
        with fine-tuning-appropriate hyperparameters: lower learning rate,
        higher dropout/weight decay for regularization, fewer epochs.

        Designed to fine-tune a pretrained autocomplete checkpoint on
        (prompt -> code) pairs with masked loss on code tokens only.

        Args:
            device: Device override (auto-detected if None)

        Returns:
            Config object with SFT settings
        """
        return cls(
            # Architecture — must match base model exactly
            n_embd=512,
            n_head=8,
            n_layer=12,
            block_size=2048,
            dropout=0.15,
            # Modern features — match base model
            attention_type="hybrid",
            position_encoding_type="rope",
            ffn_type="swiglu",
            deltanet_ratio=3,
            use_moe=False,
            n_kv_head=2,
            # Vocabulary — must match base model tokenizer
            vocab_size=24000,
            # Training — lower LR, stronger regularization for fine-tuning
            batch_size=8,
            max_epochs=20,
            learning_rate=2e-6,
            weight_decay=0.05,
            use_scheduler=True,
            warmup_epochs=1,
            eval_interval=1,
            eval_iters=50,
            save_interval=2,
            max_batches_per_epoch=1000,
            grad_clip=1.0,
            # Generation
            default_max_tokens=100,
            default_temperature=0.7,
            default_top_k=50,
            # System
            device=device,
            seed=42,
            fp16=False,
            log_level="INFO",
        )
