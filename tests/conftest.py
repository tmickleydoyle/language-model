"""Shared fixtures."""

import pytest
import torch

from language_model.config import Config


@pytest.fixture(autouse=True)
def seed_rng() -> None:
    """Seed every test: Config does not reseed the global RNG as a side effect."""
    torch.manual_seed(1337)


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
