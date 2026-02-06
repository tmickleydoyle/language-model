"""GPT model wrapper for sequence classification tasks.

Adds a classification head on top of the existing GPT model architecture.
"""

import logging
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gpt import RMSNorm

logger = logging.getLogger(__name__)


class GPTForSequenceClassification(nn.Module):
    """GPT model with a classification head for sequence classification.

    Wraps the ModernGPTLanguageModel and adds a classification head.
    Supports different pooling strategies for extracting sequence representations.

    Args:
        config: Configuration object with model hyperparameters
        num_classes: Number of output classes
        pooling_strategy: How to pool hidden states ('last', 'first', or 'mean')
    """

    def __init__(
        self,
        config: Any,
        num_classes: int,
        pooling_strategy: str = 'last',
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0
    ):
        super().__init__()

        self.config = config
        self.num_classes = num_classes
        self.pooling_strategy = pooling_strategy
        self.label_smoothing = label_smoothing

        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

        # Validate pooling strategy
        valid_strategies = ('last', 'first', 'mean')
        if pooling_strategy not in valid_strategies:
            raise ValueError(
                f"pooling_strategy must be one of {valid_strategies}, "
                f"got '{pooling_strategy}'"
            )

        # Create the backbone model (without LM head)
        self.backbone = _GPTBackbone(config)

        # Classification head: Linear -> GELU -> Dropout -> Linear
        self.classifier = nn.Sequential(
            nn.Linear(config.n_embd, config.n_embd),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.n_embd, num_classes)
        )

        # Initialize classifier weights
        self._init_classifier_weights()

        logger.info(
            f"GPTForSequenceClassification initialized: "
            f"{num_classes} classes, {pooling_strategy} pooling"
        )

    def _init_classifier_weights(self):
        """Initialize classifier head weights."""
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def get_hidden_states(
        self,
        idx: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Get hidden states from the backbone.

        Args:
            idx: Input token IDs of shape (batch_size, seq_len)
            attention_mask: Optional attention mask (not used by backbone,
                           but used for pooling)

        Returns:
            Hidden states of shape (batch_size, seq_len, n_embd)
        """
        return self.backbone(idx)

    def pool_hidden_states(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Pool hidden states into a single vector.

        Args:
            hidden_states: Hidden states of shape (batch_size, seq_len, n_embd)
            attention_mask: Attention mask of shape (batch_size, seq_len)
                           with 1s for real tokens and 0s for padding

        Returns:
            Pooled representation of shape (batch_size, n_embd)
        """
        if self.pooling_strategy == 'last':
            # Get the last non-padded token for each sequence
            if attention_mask is not None:
                # Find the position of the last real token
                seq_lengths = attention_mask.sum(dim=1) - 1
                batch_size = hidden_states.shape[0]
                pooled = hidden_states[
                    torch.arange(batch_size, device=hidden_states.device),
                    seq_lengths
                ]
            else:
                # If no mask, use the actual last token
                pooled = hidden_states[:, -1, :]

        elif self.pooling_strategy == 'first':
            # Use the first token (typically BOS)
            pooled = hidden_states[:, 0, :]

        elif self.pooling_strategy == 'mean':
            # Mean pooling over non-padded tokens
            if attention_mask is not None:
                # Expand mask to match hidden states dimension
                mask_expanded = attention_mask.unsqueeze(-1).float()
                sum_hidden = (hidden_states * mask_expanded).sum(dim=1)
                count = mask_expanded.sum(dim=1).clamp(min=1)
                pooled = sum_hidden / count
            else:
                pooled = hidden_states.mean(dim=1)

        return pooled

    def forward(
        self,
        idx: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass for classification.

        Args:
            idx: Input token IDs of shape (batch_size, seq_len)
            attention_mask: Attention mask of shape (batch_size, seq_len)
            labels: Optional class labels of shape (batch_size,)

        Returns:
            Tuple of (logits, loss):
                - logits: Classification logits of shape (batch_size, num_classes)
                - loss: Cross-entropy loss if labels provided, else None
        """
        # Get hidden states from backbone
        hidden_states = self.get_hidden_states(idx, attention_mask)

        # Pool to get sequence representation
        pooled = self.pool_hidden_states(hidden_states, attention_mask)

        # Apply classification head
        logits = self.classifier(pooled)

        # Compute loss if labels provided
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits, labels,
                weight=self.class_weights,
                label_smoothing=self.label_smoothing
            )

        return logits, loss

    def predict(
        self,
        idx: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Get predicted class labels.

        Args:
            idx: Input token IDs of shape (batch_size, seq_len)
            attention_mask: Attention mask of shape (batch_size, seq_len)

        Returns:
            Predicted labels of shape (batch_size,)
        """
        self.eval()
        with torch.no_grad():
            logits, _ = self.forward(idx, attention_mask)
            predictions = logits.argmax(dim=-1)
        return predictions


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
        self.blocks = nn.ModuleList([
            ModernTransformerBlock(config) for _ in range(config.n_layer)
        ])

        # Final normalization
        self.norm = RMSNorm(config.n_embd)

        # Initialize weights
        self.apply(self._init_weights)

        logger.info(f"GPT backbone initialized: {self._count_parameters():,} parameters")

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


def create_classification_model(
    config: Any,
    num_classes: int,
    pooling_strategy: str = 'last',
    class_weights: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.0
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
    # Set default values for config if not present
    if not hasattr(config, 'n_kv_head') or config.n_kv_head is None:
        config.n_kv_head = max(1, config.n_head // 4)

    model = GPTForSequenceClassification(
        config, num_classes, pooling_strategy,
        class_weights=class_weights,
        label_smoothing=label_smoothing
    )
    model = model.to(config.device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    logger.info(f"Created classification model: {total_params:,} total params")
    logger.info(f"  Trainable params: {trainable_params:,}")
    logger.info(f"  Num classes: {num_classes}")
    logger.info(f"  Pooling strategy: {pooling_strategy}")

    return model
