"""Tests for the config module."""

import pytest
import torch

from language_model.config import Config


class TestConfig:
    """Test cases for Config class."""

    def test_default_config_creation(self):
        config = Config()
        assert config.vocab_size == 50257
        assert config.n_embd == 768
        assert config.n_head == 12
        assert config.n_layer == 12
        assert config.block_size == 2048
        assert config.dropout == 0.1
        assert config.device in ["cuda", "mps", "cpu"]

    def test_custom_config_creation(self):
        config = Config(
            vocab_size=1000,
            n_embd=256,
            n_head=8,
            n_layer=6,
            block_size=512,
            dropout=0.2,
            device="cpu",
        )
        assert config.vocab_size == 1000
        assert config.n_embd == 256
        assert config.n_head == 8
        assert config.n_layer == 6
        assert config.block_size == 512
        assert config.dropout == 0.2
        assert config.device == "cpu"

    def test_derived_defaults(self):
        config = Config(n_embd=384, n_head=8, device="cpu")
        assert config.n_kv_head == 2
        assert config.ffn_dim == 1024
        assert config.head_dim == 48

    @pytest.mark.parametrize(
        "field", ["vocab_size", "n_embd", "n_head", "n_layer", "block_size"]
    )
    @pytest.mark.parametrize("value", [0, -1])
    def test_sizes_must_be_positive(self, field, value):
        with pytest.raises(ValueError, match=f"{field} must be positive"):
            Config(**{field: value})

    @pytest.mark.parametrize("dropout", [-0.1, 1.5])
    def test_dropout_must_be_a_probability(self, dropout):
        with pytest.raises(ValueError, match="dropout must be between 0 and 1"):
            Config(dropout=dropout)

    def test_n_embd_must_be_divisible_by_n_head(self):
        with pytest.raises(ValueError, match="n_embd must be divisible by n_head"):
            Config(n_embd=100, n_head=7)

    def test_n_head_must_be_divisible_by_n_kv_head(self):
        with pytest.raises(ValueError, match="n_head must be divisible by n_kv_head"):
            Config(n_embd=64, n_head=4, n_kv_head=3)

    def test_head_dimension_must_be_even(self):
        with pytest.raises(ValueError, match="must be even"):
            Config(n_embd=60, n_head=4)

    def test_top_k_experts_cannot_exceed_num_experts(self):
        with pytest.raises(ValueError, match="top_k_experts"):
            Config(use_moe=True, num_experts=4, top_k_experts=5)

    def test_training_settings_are_not_config_fields(self):
        with pytest.raises(TypeError, match="learning_rate"):
            Config(learning_rate=1e-4)

    def test_dict_round_trip(self):
        config = Config(vocab_size=1000, n_embd=240, n_head=6, device="cpu")
        config_dict = config.to_dict()

        assert config_dict["vocab_size"] == 1000
        assert config_dict["n_kv_head"] == 1
        assert set(config_dict) == set(Config.__dataclass_fields__)
        assert Config.from_dict(config_dict) == config

    def test_from_dict_fills_in_defaults(self):
        config = Config.from_dict({"vocab_size": 1000, "device": "cpu"})
        assert config.vocab_size == 1000
        assert config.n_layer == 12

    def test_config_repr(self):
        repr_str = repr(Config(vocab_size=1000))
        assert "Config" in repr_str
        assert "vocab_size=1000" in repr_str

    def test_config_equality(self):
        config1 = Config(vocab_size=1000, n_embd=240, n_head=6)
        config2 = Config(vocab_size=1000, n_embd=240, n_head=6)
        config3 = Config(vocab_size=2000, n_embd=240, n_head=6)

        assert config1 == config2
        assert config1 != config3

    def test_device_auto_resolution(self):
        resolved_device = Config(device="auto").device

        if torch.cuda.is_available():
            assert resolved_device == "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            assert resolved_device == "mps"
        else:
            assert resolved_device == "cpu"

    def test_explicit_device_is_kept(self):
        assert Config(device="cpu").device == "cpu"
        assert Config(device="cuda").device == "cuda"
