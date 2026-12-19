"""A thin wrapper around a HuggingFace ``tokenizers`` tokenizer."""

import hashlib
from pathlib import Path
from typing import Any, Optional, Union

from tokenizers import Tokenizer

# Special tokens of a code model, after the four every tokenizer has. The names
# are the ones llama.cpp looks for (fill-in-the-middle, repository and file
# markers, ChatML turns, tool calls), so an exported model works behind its
# /infill and chat endpoints as it is. The reserved ones are there because a
# token added later changes the vocabulary size, and with it every checkpoint.
CODE_SPECIAL_TOKENS = [
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<|im_start|>",
    "<|im_end|>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    *(f"<|reserved_{index}|>" for index in range(16)),
]


class HFTokenizer:
    """A BPE tokenizer loaded from ``tokenizer.json``, with its special tokens."""

    # Special tokens; load() replaces the ids with the tokenizer's own
    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"

    PAD_TOKEN_ID = 0
    UNK_TOKEN_ID = 1
    BOS_TOKEN_ID = 2
    EOS_TOKEN_ID = 3

    def __init__(self, tokenizer_path: Optional[Union[str, Path]] = None) -> None:
        """Initialize tokenizer, optionally loading from path."""
        self._tokenizer: Any = None
        # The same tokenizer, reading the names of special tokens as text
        self._literal: Any = None
        # Identifies the tokenizer file, so data and models can say which
        # tokenizer they were made with.
        self.fingerprint: Optional[str] = None
        if tokenizer_path:
            self.load(tokenizer_path)

    def load(self, tokenizer_path: Union[str, Path]) -> None:
        """Load tokenizer from HuggingFace JSON format."""
        path = Path(tokenizer_path)

        # Handle both directory and direct file path
        if path.is_dir():
            tokenizer_file = path / "tokenizer.json"
        elif path.suffix == ".json":
            tokenizer_file = path
        else:
            # Try adding .json
            tokenizer_file = Path(str(path) + ".json")
            if not tokenizer_file.exists():
                tokenizer_file = path / "tokenizer.json"

        if not tokenizer_file.exists():
            raise FileNotFoundError(f"Tokenizer not found at {tokenizer_file}")

        self._tokenizer = Tokenizer.from_file(str(tokenizer_file))
        self._literal = Tokenizer.from_file(str(tokenizer_file))
        self._literal.encode_special_tokens = True
        self.fingerprint = hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()[:16]

        # Verify special tokens
        vocab = self._tokenizer.get_vocab()
        assert self.PAD_TOKEN in vocab, f"Missing {self.PAD_TOKEN} token"
        assert self.BOS_TOKEN in vocab, f"Missing {self.BOS_TOKEN} token"
        assert self.EOS_TOKEN in vocab, f"Missing {self.EOS_TOKEN} token"

        # Update token IDs from actual vocab
        self.PAD_TOKEN_ID = vocab[self.PAD_TOKEN]
        self.UNK_TOKEN_ID = vocab.get(self.UNK_TOKEN, 1)
        self.BOS_TOKEN_ID = vocab[self.BOS_TOKEN]
        self.EOS_TOKEN_ID = vocab[self.EOS_TOKEN]

    def check_fingerprint(self, expected: Optional[str], owner: str) -> None:
        """Raise if ``owner`` (token files or a model) was made with another tokenizer.

        Two tokenizers of the same size are interchangeable as far as shapes
        go, and produce nonsense. ``expected`` is None for data and
        checkpoints written before fingerprints were recorded.
        """
        if expected is not None and expected != self.fingerprint:
            raise ValueError(
                f"{owner} was made with a different tokenizer (fingerprint "
                f"{expected}; this one is {self.fingerprint}). Use the tokenizer "
                "it was made with."
            )

    @property
    def vocab_size(self) -> int:
        """Return vocabulary size."""
        return self._tokenizer.get_vocab_size()

    @property
    def has_code_tokens(self) -> bool:
        """Whether the tokenizer was trained with ``CODE_SPECIAL_TOKENS``."""
        return self._tokenizer.token_to_id(CODE_SPECIAL_TOKENS[0]) is not None

    def special_id(self, token: str) -> int:
        """The id of a special token such as ``<|fim_prefix|>``."""
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(
                f"The tokenizer has no {token} token. A code model needs one "
                "trained with train_autocomplete_tokenizer.py --code-tokens."
            )
        return token_id

    def encode(self, text: str) -> list:
        """Encode text to token IDs."""
        encoded = self._tokenizer.encode(text)
        return encoded.ids

    def encode_literal(self, text: str) -> list:
        """Encode text in which the name of a special token is just characters.

        Source code and anything a user typed go through here: a file that
        contains the string ``<eos>`` must not end the sequence.
        """
        return self._literal.encode(text).ids

    def decode(self, token_ids: list, skip_special_tokens: bool = False) -> str:
        """Decode token IDs to text."""
        if skip_special_tokens:
            # Filter out special tokens
            special_ids = {self.PAD_TOKEN_ID, self.BOS_TOKEN_ID, self.EOS_TOKEN_ID}
            token_ids = [t for t in token_ids if t not in special_ids]
        return self._tokenizer.decode(token_ids)
