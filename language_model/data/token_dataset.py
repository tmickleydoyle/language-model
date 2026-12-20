"""Memory-mapped token datasets for causal language modelling.

Tokens live on disk as a flat array of unsigned integers (two bytes per token
for vocabularies up to 65,536) next to a ``meta.json`` describing them. Training
reads random windows through ``np.memmap``, so resident memory does not grow
with corpus size.

A window may start at any token, unless the data comes with an index of window
starts (``<split>.idx``). Data made of samples that only make sense from their
first token, such as a fill-in-the-middle prompt and its answer, records where
each sample starts, and training then only begins a window there.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch

META_FILE = "meta.json"
STARTS_DTYPE = np.dtype(np.uint64)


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


def write_window_starts(
    data_dir: Union[str, Path], split: str, starts: Sequence[int]
) -> None:
    """Record the token offsets in ``<split>.bin`` where a window may start."""
    np.asarray(starts, dtype=STARTS_DTYPE).tofile(Path(data_dir) / f"{split}.idx")


def write_meta(
    data_dir: Union[str, Path],
    vocab_size: int,
    token_counts: Dict[str, int],
    tokenizer: Optional[str] = None,
    window_starts: Optional[Dict[str, int]] = None,
) -> None:
    """Describe the token files in ``data_dir`` (one ``<split>.bin`` per split).

    ``tokenizer`` is the fingerprint of the tokenizer that produced them, and
    ``window_starts`` the number of entries in each split's ``<split>.idx``.
    """
    meta: Dict[str, Any] = {
        "vocab_size": vocab_size,
        "dtype": token_dtype(vocab_size).name,
        "tokens": token_counts,
        "tokenizer": tokenizer,
    }
    if window_starts is not None:
        meta["window_starts"] = window_starts
    with open(Path(data_dir) / META_FILE, "w") as f:
        json.dump(meta, f, indent=2)


class TokenDataset:
    """Random fixed-length windows over one memory-mapped split.

    With an index of window starts, a window begins at one of them; a start
    too close to the end of the split to fill a window is left out.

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

        self.starts: Optional[np.ndarray] = None
        if "window_starts" in meta:
            starts = np.fromfile(data_dir / f"{split}.idx", dtype=STARTS_DTYPE)
            if len(starts) != meta["window_starts"][split]:
                raise ValueError(
                    f"{split}.idx holds {len(starts):,} window starts but meta.json "
                    f"records {meta['window_starts'][split]:,}; the file is "
                    "truncated or stale"
                )
            starts = starts.astype(np.int64)
            self.starts = starts[starts + block_size < len(self.tokens)]
        if len(self) <= 0:
            raise ValueError(
                f"{split} split has {len(self.tokens):,} tokens, too few for "
                f"block_size {block_size}"
            )

    def __len__(self) -> int:
        """Number of distinct windows."""
        if self.starts is not None:
            return len(self.starts)
        return len(self.tokens) - self.block_size

    def get_batch(
        self,
        batch_size: int,
        device: Union[str, torch.device],
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample ``batch_size`` windows; pass a seeded generator for fixed batches."""
        starts = torch.randint(0, len(self), (batch_size,), generator=generator).numpy()
        if self.starts is not None:
            starts = self.starts[starts]
        window = starts[:, None] + np.arange(self.block_size + 1)
        chunk = torch.from_numpy(self.tokens[window].astype(np.int64))
        if torch.device(device).type == "cuda":
            chunk = chunk.pin_memory().to(device, non_blocking=True)
        else:
            chunk = chunk.to(device)
        return chunk[:, :-1], chunk[:, 1:]
