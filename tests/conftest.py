"""Shared fixtures."""

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from language_model.config import Config
from language_model.tokenizer_hf import CODE_SPECIAL_TOKENS, HFTokenizer

TEXTS = ["the cat sat on the mat", "the dog sat on the log", "a cat and a dog"] * 20
BASE_SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]


def build_tokenizer(directory, special_tokens) -> None:
    """A small BPE tokenizer, built the way train_autocomplete_tokenizer.py does."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300 + len(special_tokens),
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(TEXTS, trainer)
    tokenizer.save(str(directory / "tokenizer.json"))


@pytest.fixture(autouse=True)
def seed_rng() -> None:
    """Seed every test: Config does not reseed the global RNG as a side effect."""
    torch.manual_seed(1337)


@pytest.fixture
def tokenizer_dir(tmp_path):
    """A directory holding a tokenizer with the four special tokens."""
    directory = tmp_path / "tokenizer"
    directory.mkdir()
    build_tokenizer(directory, BASE_SPECIAL_TOKENS)
    return directory


@pytest.fixture
def code_tokenizer_dir(tmp_path):
    """A directory holding a tokenizer that also has the tokens of a code model."""
    directory = tmp_path / "code_tokenizer"
    directory.mkdir()
    build_tokenizer(directory, BASE_SPECIAL_TOKENS + CODE_SPECIAL_TOKENS)
    return directory


@pytest.fixture
def code_tokenizer(code_tokenizer_dir) -> HFTokenizer:
    return HFTokenizer(code_tokenizer_dir)


@pytest.fixture
def small_model_config() -> Config:
    """Create a very small model configuration for fast testing."""
    return Config(
        vocab_size=50,
        n_embd=32,
        n_head=2,
        n_layer=1,
        block_size=16,
        dropout=0.0,
        device="cpu",
    )
