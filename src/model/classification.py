"""GPT model wrappers for sequence classification and regression tasks.

Provides standard cross-entropy classification and continuous regression
heads on top of the GPT backbone architecture.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gpt import RMSNorm

logger = logging.getLogger(__name__)


class _GPTBackbone(nn.Module):
    """GPT backbone without the LM head.

    Extracts hidden states from the transformer for downstream tasks.
    """

    def __init__(self, config: Any):
        super().__init__()

        self.config = config
        self.vocab_size = config.vocab_size

        # Token embedding
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)

        # Import here to avoid circular import
        from .gpt import ModernTransformerBlock

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [ModernTransformerBlock(config, layer_idx=i) for i in range(config.n_layer)]
        )

        # Final normalization
        self.norm = RMSNorm(config.n_embd)

        # Initialize weights
        self.apply(self._init_weights)

        logger.info(
            f"GPT backbone initialized: {self._count_parameters():,} parameters"
        )

    def _init_weights(self, module: nn.Module):
        """Initialize weights."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def _count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Get hidden states from the transformer.

        Args:
            idx: Input token IDs of shape (batch_size, seq_len)

        Returns:
            Hidden states of shape (batch_size, seq_len, n_embd)
        """
        # Token embeddings
        x = self.token_embedding(idx)

        # Apply transformer blocks
        for block in self.blocks:
            x, _ = block(x)

        # Final normalization
        x = self.norm(x)

        return x


class _ClassificationBase(nn.Module):
    """Base class for classification models using a GPT backbone.

    Provides shared backbone, pooling, and weight initialization logic.
    Subclasses implement their own classification head and loss computation.
    """

    VALID_POOLING_STRATEGIES = ("last", "first", "mean")

    def __init__(
        self,
        config: Any,
        num_classes: int,
        pooling_strategy: str = "last",
    ):
        super().__init__()

        self.config = config
        self.num_classes = num_classes
        self.pooling_strategy = pooling_strategy

        if pooling_strategy not in self.VALID_POOLING_STRATEGIES:
            raise ValueError(
                f"pooling_strategy must be one of {self.VALID_POOLING_STRATEGIES}, "
                f"got '{pooling_strategy}'"
            )

        self.backbone = _GPTBackbone(config)

    def _init_head_weights(self, head: nn.Module):
        """Initialize classification head weights."""
        for module in head.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def get_hidden_states(
        self, idx: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Get hidden states from the backbone."""
        return self.backbone(idx)

    def pool_hidden_states(
        self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Pool hidden states into a single vector.

        Args:
            hidden_states: Hidden states of shape (batch_size, seq_len, n_embd)
            attention_mask: Attention mask of shape (batch_size, seq_len)

        Returns:
            Pooled representation of shape (batch_size, n_embd)
        """
        if self.pooling_strategy == "last":
            if attention_mask is not None:
                seq_lengths = attention_mask.sum(dim=1) - 1
                batch_size = hidden_states.shape[0]
                pooled = hidden_states[
                    torch.arange(batch_size, device=hidden_states.device), seq_lengths
                ]
            else:
                pooled = hidden_states[:, -1, :]

        elif self.pooling_strategy == "first":
            pooled = hidden_states[:, 0, :]

        elif self.pooling_strategy == "mean":
            if attention_mask is not None:
                mask_expanded = attention_mask.unsqueeze(-1).float()
                sum_hidden = (hidden_states * mask_expanded).sum(dim=1)
                count = mask_expanded.sum(dim=1).clamp(min=1)
                pooled = sum_hidden / count
            else:
                pooled = hidden_states.mean(dim=1)

        return pooled


class GPTForSequenceClassification(_ClassificationBase):
    """GPT model with a classification head for sequence classification.

    Uses standard cross-entropy loss for unordered multi-class classification.

    Args:
        config: Configuration object with model hyperparameters
        num_classes: Number of output classes
        pooling_strategy: How to pool hidden states ('last', 'first', or 'mean')
        class_weights: Optional per-class weights for the loss function
        label_smoothing: Label smoothing factor (0.0 = no smoothing)
    """

    def __init__(
        self,
        config: Any,
        num_classes: int,
        pooling_strategy: str = "last",
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__(config, num_classes, pooling_strategy)

        self.label_smoothing = label_smoothing

        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

        self.classifier = nn.Sequential(
            nn.Linear(config.n_embd, config.n_embd),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.n_embd, num_classes),
        )

        self._init_head_weights(self.classifier)

        logger.info(
            f"GPTForSequenceClassification initialized: "
            f"{num_classes} classes, {pooling_strategy} pooling"
        )

    def forward(
        self,
        idx: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass for classification.

        Args:
            idx: Input token IDs of shape (batch_size, seq_len)
            attention_mask: Attention mask of shape (batch_size, seq_len)
            labels: Optional class labels of shape (batch_size,)

        Returns:
            Tuple of (logits, loss)
        """
        hidden_states = self.get_hidden_states(idx, attention_mask)
        pooled = self.pool_hidden_states(hidden_states, attention_mask)
        logits = self.classifier(pooled)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits,
                labels,
                weight=self.class_weights,
                label_smoothing=self.label_smoothing,
            )

        return logits, loss

    def predict(
        self, idx: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Get predicted class labels."""
        self.eval()
        with torch.no_grad():
            logits, _ = self.forward(idx, attention_mask)
            predictions = logits.argmax(dim=-1)
        return predictions


class GPTForRegression(_ClassificationBase):
    """GPT model with a regression head for continuous score prediction.

    Outputs a single scalar score per input and uses MSE loss for training.
    Routing categories (small/medium/large) are derived at inference time
    by applying configurable thresholds to the predicted score.

    Args:
        config: Configuration object with model hyperparameters
        num_classes: Number of routing categories (used for compatibility)
        pooling_strategy: How to pool hidden states ('last', 'first', or 'mean')
    """

    DEFAULT_THRESHOLDS = {"small_max": 3.5, "medium_max": 7.5}

    def __init__(
        self,
        config: Any,
        num_classes: int,
        pooling_strategy: str = "last",
    ):
        super().__init__(config, num_classes, pooling_strategy)

        self.head = nn.Sequential(
            nn.Linear(config.n_embd, config.n_embd),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.n_embd, 1),
        )

        self._init_head_weights(self.head)

        logger.info(
            f"GPTForRegression initialized: 1 output, {pooling_strategy} pooling"
        )

    def forward(
        self,
        idx: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass for regression.

        Args:
            idx: Input token IDs of shape (batch_size, seq_len)
            attention_mask: Attention mask of shape (batch_size, seq_len)
            targets: Optional float targets of shape (batch_size,)

        Returns:
            Tuple of (score, loss):
                - score: Predicted score of shape (batch_size, 1)
                - loss: MSE loss if targets provided, else None
        """
        hidden_states = self.get_hidden_states(idx, attention_mask)
        pooled = self.pool_hidden_states(hidden_states, attention_mask)
        score = self.head(pooled)

        loss = None
        if targets is not None:
            loss = F.mse_loss(score.squeeze(-1), targets)

        return score, loss

    def predict(
        self, idx: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Get predicted raw scores.

        Returns:
            Predicted scores of shape (batch_size,)
        """
        self.eval()
        with torch.no_grad():
            score, _ = self.forward(idx, attention_mask)
        return score.squeeze(-1)

    def predict_with_category(
        self,
        idx: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        thresholds: Optional[Dict[str, float]] = None,
    ) -> Tuple[torch.Tensor, List[str]]:
        """Get predicted scores and routing categories.

        Thresholds:
            score <= small_max  -> "small"
            small_max < score <= medium_max -> "medium"
            score > medium_max -> "large"

        Returns:
            Tuple of (scores, categories)
        """
        if thresholds is None:
            thresholds = self.DEFAULT_THRESHOLDS
        small_max = thresholds["small_max"]
        medium_max = thresholds["medium_max"]

        scores = self.predict(idx, attention_mask)

        categories = []
        for s in scores.cpu().tolist():
            if s <= small_max:
                categories.append("small")
            elif s <= medium_max:
                categories.append("medium")
            else:
                categories.append("large")

        return scores, categories


def create_classification_model(
    config: Any,
    num_classes: int,
    pooling_strategy: str = "last",
    class_weights: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0,
) -> GPTForSequenceClassification:
    """Create a GPT model for sequence classification.

    Args:
        config: Configuration object with model hyperparameters
        num_classes: Number of output classes
        pooling_strategy: How to pool hidden states ('last', 'first', 'mean')
        class_weights: Optional tensor of per-class weights for the loss function
        label_smoothing: Label smoothing factor (0.0 = no smoothing)

    Returns:
        GPTForSequenceClassification model
    """
    if not hasattr(config, "n_kv_head") or config.n_kv_head is None:
        config.n_kv_head = max(1, config.n_head // 4)

    model = GPTForSequenceClassification(
        config,
        num_classes,
        pooling_strategy,
        class_weights=class_weights,
        label_smoothing=label_smoothing,
    )
    model = model.to(config.device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(f"Created classification model: {total_params:,} total params")
    logger.info(f"  Trainable params: {trainable_params:,}")
    logger.info(f"  Num classes: {num_classes}")
    logger.info(f"  Pooling strategy: {pooling_strategy}")

    return model


def create_regression_model(
    config: Any,
    num_classes: int = 3,
    pooling_strategy: str = "last",
) -> GPTForRegression:
    """Create a GPT model for regression.

    Args:
        config: Configuration object with model hyperparameters
        num_classes: Number of routing categories (for compatibility)
        pooling_strategy: How to pool hidden states ('last', 'first', 'mean')

    Returns:
        GPTForRegression model
    """
    if not hasattr(config, "n_kv_head") or config.n_kv_head is None:
        config.n_kv_head = max(1, config.n_head // 4)

    model = GPTForRegression(config, num_classes, pooling_strategy)
    model = model.to(config.device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(f"Created regression model: {total_params:,} total params")
    logger.info(f"  Trainable params: {trainable_params:,}")
    logger.info(f"  Pooling strategy: {pooling_strategy}")

    return model
