"""Memory-mapped token datasets for causal language modelling.

Tokens live on disk as a flat array of unsigned integers (two bytes per token
for vocabularies up to 65,536) next to a ``meta.json`` describing them. Training
reads random windows through ``np.memmap``, so resident memory does not grow
with corpus size.
"""

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch

META_FILE = "meta.json"


def token_dtype(vocab_size: int) -> np.dtype:
    """Smallest unsigned integer type that can hold every token id."""
    return np.dtype(np.uint16 if vocab_size <= 2**16 else np.uint32)


class TokenFileWriter:
    """Append token ids to a binary file without holding the corpus in memory."""

    def __init__(self, path: Union[str, Path], vocab_size: int) -> None:
        self.dtype = token_dtype(vocab_size)
        self.count = 0
        self._file = open(path, "wb")

    def write(self, tokens: Sequence[int]) -> None:
        """Append one sequence of token ids."""
        np.asarray(tokens, dtype=self.dtype).tofile(self._file)
        self.count += len(tokens)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "TokenFileWriter":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def write_meta(
    data_dir: Union[str, Path],
    vocab_size: int,
    token_counts: Dict[str, int],
    tokenizer: Optional[str] = None,
) -> None:
    """Describe the token files in ``data_dir`` (one ``<split>.bin`` per split).

    ``tokenizer`` is the fingerprint of the tokenizer that produced them.
    """
    meta = {
        "vocab_size": vocab_size,
        "dtype": token_dtype(vocab_size).name,
        "tokens": token_counts,
        "tokenizer": tokenizer,
    }
    with open(Path(data_dir) / META_FILE, "w") as f:
        json.dump(meta, f, indent=2)


class TokenDataset:
    """Random fixed-length windows over one memory-mapped split.

    Args:
        data_dir: Directory holding ``<split>.bin`` and ``meta.json``
        split: Split name, e.g. "train" or "val"
        block_size: Window length; targets are the inputs shifted by one token
    """

    def __init__(self, data_dir: Union[str, Path], split: str, block_size: int) -> None:
        data_dir = Path(data_dir)
        with open(data_dir / META_FILE) as f:
            meta = json.load(f)

        self.vocab_size: int = meta["vocab_size"]
        self.tokenizer_fingerprint: Optional[str] = meta.get("tokenizer")
        self.block_size = block_size
        self.tokens = np.memmap(
            data_dir / f"{split}.bin", dtype=meta["dtype"], mode="r"
        )

        if len(self.tokens) != meta["tokens"][split]:
            raise ValueError(
                f"{split}.bin holds {len(self.tokens):,} tokens but meta.json "
                f"records {meta['tokens'][split]:,}; the file is truncated or stale"
            )
        if len(self) <= 0:
            raise ValueError(
                f"{split} split has {len(self.tokens):,} tokens, too few for "
                f"block_size {block_size}"
            )

    def __len__(self) -> int:
        """Number of distinct windows."""
        return len(self.tokens) - self.block_size

    def get_batch(
        self,
        batch_size: int,
        device: Union[str, torch.device],
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample ``batch_size`` windows; pass a seeded generator for fixed batches."""
        starts = torch.randint(0, len(self), (batch_size,), generator=generator)
        window = starts.numpy()[:, None] + np.arange(self.block_size + 1)
        chunk = torch.from_numpy(self.tokens[window].astype(np.int64))
        if torch.device(device).type == "cuda":
            chunk = chunk.pin_memory().to(device, non_blocking=True)
        else:
            chunk = chunk.to(device)
        return chunk[:, :-1], chunk[:, 1:]
