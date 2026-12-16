"""Classification dataset for sequence classification tasks.

Provides a PyTorch Dataset for loading pre-tokenized classification data.
"""

from pathlib import Path
from typing import Dict, Tuple, Union

import torch
from torch.utils.data import Dataset


class ClassificationDataset(Dataset):
    """Dataset for sequence classification tasks.

    Loads pre-tokenized data with labels from .pt files created by
    the pretokenization script.

    Args:
        data_path: Path to the .pt file containing tokenized data
        max_length: Maximum sequence length (for padding/truncation)
        pad_token_id: Token ID to use for padding
    """

    def __init__(
        self,
        data_path: Union[str, Path],
        max_length: int = 512,
        pad_token_id: int = 0,
        max_samples: int | None = None
    ):
        data_path = Path(data_path)
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")

        data = torch.load(data_path, weights_only=False)

        self.tokens_list = data['tokens']
        self.labels = data['labels']
        self.label_map = data['label_map']
        self.num_classes = data['num_classes']
        self.max_length = max_length
        self.pad_token_id = pad_token_id

        if max_samples is not None and len(self.tokens_list) > max_samples:
            self.tokens_list = self.tokens_list[:max_samples]
            self.labels = self.labels[:max_samples]

    def __len__(self) -> int:
        return len(self.tokens_list)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single example.

        Returns:
            Dictionary containing:
                - input_ids: Tensor of token IDs (padded to max_length)
                - attention_mask: Tensor of 1s for real tokens, 0s for padding
                - labels: Scalar tensor with the class label
        """
        tokens = self.tokens_list[idx]
        label = self.labels[idx]

        # Truncate if necessary
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]

        # Create attention mask (1 for real tokens, 0 for padding)
        seq_len = len(tokens)
        attention_mask = [1] * seq_len

        # Pad to max_length
        if seq_len < self.max_length:
            pad_len = self.max_length - seq_len
            tokens = tokens + [self.pad_token_id] * pad_len
            attention_mask = attention_mask + [0] * pad_len

        return {
            'input_ids': torch.tensor(tokens, dtype=torch.long),
            'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
            'labels': torch.tensor(label, dtype=torch.long)
        }

    def get_batch(
        self,
        batch_size: int,
        device: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get a random batch of examples.

        Args:
            batch_size: Number of examples in the batch
            device: Device to place tensors on

        Returns:
            Tuple of (input_ids, attention_mask, labels)
        """
        indices = torch.randint(len(self), (batch_size,))

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for idx in indices:
            example = self[idx.item()]
            batch_input_ids.append(example['input_ids'])
            batch_attention_mask.append(example['attention_mask'])
            batch_labels.append(example['labels'])

        input_ids = torch.stack(batch_input_ids).to(device)
        attention_mask = torch.stack(batch_attention_mask).to(device)
        labels = torch.stack(batch_labels).to(device)

        return input_ids, attention_mask, labels

    def get_label_name(self, label_id: int) -> str:
        """Get the language name for a label ID."""
        reverse_map = {v: k for k, v in self.label_map.items()}
        return reverse_map.get(label_id, f"Unknown({label_id})")
