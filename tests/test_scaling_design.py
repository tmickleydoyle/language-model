"""Tests for the guarantees the scalable model design depends on."""

import logging
import math
import sys
from pathlib import Path

import pytest
import torch

from language_model.config import SCALE_LADDER, Config
from language_model.model import gpt
from language_model.model.gpt import GPTLanguageModel, MixtureOfExperts


def make_config(**overrides) -> Config:
    """Small dense model; overrides replace individual fields."""
    fields = dict(
        vocab_size=200,
        n_embd=64,
        n_head=4,
        n_kv_head=2,
        n_layer=3,
        block_size=32,
        dropout=0.0,
        device="cpu",
    )
    fields.update(overrides)
    return Config(**fields)


MOE = dict(use_moe=True, num_experts=4, top_k_experts=2, ffn_dim=64)


def randomize(model: torch.nn.Module) -> None:
    """Give every matrix large weights so tiny-init effects cannot hide a bug."""
    for param in model.parameters():
        if param.ndim == 2:
            torch.nn.init.normal_(param, std=0.2)


class TestPositionalInformation:
    def test_prefix_order_changes_prediction(self):
        """With one layer, only positional encoding can tell prefix orders apart."""
        model = GPTLanguageModel(make_config(n_layer=1)).eval()
        randomize(model)
        tokens = torch.randint(0, 200, (1, 24))
        shuffled = tokens.clone()
        shuffled[0, :-1] = tokens[0, :-1][torch.randperm(23)]

        with torch.no_grad():
            original = model(tokens)[0][0, -1]
            permuted = model(shuffled)[0][0, -1]

        assert (original - permuted).abs().max() > 1e-2

    @pytest.mark.parametrize("overrides", [{}, MOE, {"qk_norm": False}])
    def test_future_tokens_do_not_leak(self, overrides):
        """Changing the last token must leave every earlier logit untouched."""
        model = GPTLanguageModel(make_config(**overrides)).eval()
        randomize(model)
        tokens = torch.randint(0, 200, (2, 24))
        changed = tokens.clone()
        changed[:, -1] = (changed[:, -1] + 7) % 200

        with torch.no_grad():
            leak = (model(tokens)[0][:, :-1] - model(changed)[0][:, :-1]).abs().max()

        assert leak < 1e-4


class TestInitialization:
    def test_weight_scales(self):
        """Only residual output projections are scaled down with depth."""
        config = make_config(n_embd=128, n_layer=8, vocab_size=2000)
        model = GPTLanguageModel(config)
        block = model.blocks[0]
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)

        assert model.lm_head.weight is model.token_embedding.weight
        assert model.token_embedding.weight.std().item() == pytest.approx(
            0.02, rel=0.05
        )
        assert block.attention.q_proj.weight.std().item() == pytest.approx(
            0.02, rel=0.1
        )
        assert block.feed_forward.gate_proj.weight.std().item() == pytest.approx(
            0.02, rel=0.1
        )
        assert block.attention.o_proj.weight.std().item() == pytest.approx(
            residual_std, rel=0.1
        )
        assert block.feed_forward.down_proj.weight.std().item() == pytest.approx(
            residual_std, rel=0.1
        )

    def test_wide_layers_are_capped_at_fan_in(self):
        """Past ~2500 inputs, std follows 1/sqrt(fan_in) instead of 0.02."""
        config = make_config(n_embd=64, ffn_dim=4096, n_layer=1)
        model = GPTLanguageModel(config)

        # down_proj reads the 4096-wide hidden layer and is a residual projection
        expected = 4096**-0.5 / math.sqrt(2)
        actual = model.blocks[0].feed_forward.down_proj.weight.std().item()
        assert actual == pytest.approx(expected, rel=0.1)

    def test_initial_loss_is_near_uniform(self):
        """A fresh model should predict close to the uniform distribution."""
        config = make_config(vocab_size=2000)
        model = GPTLanguageModel(config)
        tokens = torch.randint(0, 2000, (4, 32))
        targets = torch.randint(0, 2000, (4, 32))

        _, loss = model(tokens, targets)

        assert loss.item() == pytest.approx(math.log(2000), abs=0.15)


class TestKeyValueCache:
    @pytest.mark.parametrize(
        "overrides", [{}, {"n_kv_head": 4}, MOE, {"qk_norm": False}]
    )
    def test_incremental_decoding_matches_full_forward(self, overrides):
        model = GPTLanguageModel(make_config(**overrides)).eval()
        randomize(model)
        tokens = torch.randint(0, 200, (2, 20))

        with torch.no_grad():
            full = model(tokens)[0]
            cache = [{} for _ in model.blocks]
            steps = [model(tokens[:, :8], kv_cache=cache)[0]]
            for position in range(8, 20):
                steps.append(
                    model(tokens[:, position : position + 1], kv_cache=cache)[0]
                )

        assert torch.allclose(torch.cat(steps, dim=1), full, atol=1e-4)

    def test_multi_token_continuation_matches_full_forward(self):
        """Feeding several new tokens on top of a cache needs its own mask."""
        model = GPTLanguageModel(make_config()).eval()
        randomize(model)
        tokens = torch.randint(0, 200, (2, 20))

        with torch.no_grad():
            full = model(tokens)[0]
            cache = [{} for _ in model.blocks]
            first = model(tokens[:, :6], kv_cache=cache)[0]
            rest = model(tokens[:, 6:], kv_cache=cache)[0]

        assert torch.allclose(torch.cat([first, rest], dim=1), full, atol=1e-4)

    def test_cache_stores_only_key_value_heads(self):
        config = make_config(n_head=4, n_kv_head=1)
        model = GPTLanguageModel(config).eval()
        cache = [{} for _ in model.blocks]

        with torch.no_grad():
            model(torch.randint(0, 200, (1, 5)), kv_cache=cache)

        assert cache[0]["k"].shape == (1, 1, 5, config.head_dim)

    def test_generate_is_identical_with_and_without_cache(self):
        model = GPTLanguageModel(make_config()).eval()
        randomize(model)
        prompt = torch.randint(0, 200, (1, 5))

        cached = model.generate(prompt, max_new_tokens=12, top_k=1)
        uncached = model.generate(prompt, max_new_tokens=12, top_k=1, use_cache=False)

        assert torch.equal(cached, uncached)

    def test_logits_processor_and_end_token_steer_generation(self):
        model = GPTLanguageModel(make_config()).eval()
        prompt = torch.randint(0, 200, (1, 5))
        seen = []

        def always_seven(idx, logits):
            seen.append(idx.shape[1])
            forced = torch.full_like(logits, float("-inf"))
            forced[:, 7] = 0.0
            return forced

        free = model.generate(prompt, max_new_tokens=4, logits_processor=always_seven)
        stopped = model.generate(
            prompt, max_new_tokens=4, logits_processor=always_seven, eos_token_id=7
        )

        assert free[0, 5:].tolist() == [7, 7, 7, 7]
        assert seen[:4] == [
            5,
            6,
            7,
            8,
        ]  # the processor sees everything generated so far
        assert stopped[0, 5:].tolist() == [7]  # stops as soon as the end token appears

    def test_generate_beyond_block_size(self):
        """Past the context window generation keeps going on a sliding window."""
        config = make_config(block_size=16)
        model = GPTLanguageModel(config).eval()
        randomize(model)
        prompt = torch.randint(0, 200, (1, 10))

        cached = model.generate(prompt, max_new_tokens=20, top_k=1)
        uncached = model.generate(prompt, max_new_tokens=20, top_k=1, use_cache=False)

        assert cached.shape == (1, 30)
        assert torch.equal(cached, uncached)


class TestTrainingMemoryAndPrecision:
    @pytest.mark.parametrize("overrides", [{}, MOE])
    def test_gradient_checkpointing_gives_identical_gradients(self, overrides):
        tokens = torch.randint(0, 200, (2, 16))
        grads = []
        for checkpointing in (False, True):
            torch.manual_seed(0)
            config = make_config(gradient_checkpointing=checkpointing, **overrides)
            model = GPTLanguageModel(config).train()
            _, loss = model(tokens, tokens)
            loss.backward()
            grads.append(model.blocks[0].attention.q_proj.weight.grad.clone())

        assert grads[0].abs().sum() > 0
        assert torch.allclose(grads[0], grads[1], atol=1e-6)

    @pytest.mark.parametrize("overrides", [{}, MOE])
    def test_bfloat16_autocast(self, overrides):
        """The training loop wraps the forward pass in autocast; the loss stays float32."""
        model = GPTLanguageModel(make_config(**overrides))
        tokens = torch.randint(0, 200, (2, 16))

        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits, loss = model(tokens, tokens)
        loss.backward()

        assert logits.dtype == torch.bfloat16
        assert loss.dtype == torch.float32
        assert torch.isfinite(loss)

    @pytest.mark.parametrize("overrides", [{}, MOE])
    @pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
    def test_chunked_loss_matches_full_loss_and_gradients(
        self, monkeypatch, overrides, label_smoothing
    ):
        # 5 positions per chunk: 32 positions split unevenly over 7 chunks
        monkeypatch.setattr(gpt, "LOSS_CHUNK_ELEMENTS", 5 * 200)
        model = GPTLanguageModel(make_config(**overrides)).train()
        tokens = torch.randint(0, 200, (2, 16))
        targets = torch.randint(0, 200, (2, 16))
        results = []
        for return_logits in (True, False):
            model.zero_grad()
            logits, loss = model(
                tokens,
                targets,
                label_smoothing=label_smoothing,
                return_logits=return_logits,
            )
            loss.backward()
            assert (logits is None) == (not return_logits)
            results.append((loss.item(), model.token_embedding.weight.grad.clone()))

        assert results[0][0] == pytest.approx(results[1][0], rel=1e-5)
        assert torch.allclose(results[0][1], results[1][1], atol=1e-6)

    @pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
    def test_ignored_targets_carry_no_loss_chunked_or_not(
        self, monkeypatch, label_smoothing
    ):
        """The mean is over the targets that count, not over every position."""
        monkeypatch.setattr(gpt, "LOSS_CHUNK_ELEMENTS", 5 * 200)
        model = GPTLanguageModel(make_config()).train()
        tokens = torch.randint(0, 200, (2, 16))
        targets = torch.randint(0, 200, (2, 16))
        targets[:, :10] = gpt.IGNORE_INDEX
        results = []
        for return_logits in (True, False):
            model.zero_grad()
            _, loss = model(
                tokens,
                targets,
                label_smoothing=label_smoothing,
                return_logits=return_logits,
            )
            loss.backward()
            results.append((loss.item(), model.token_embedding.weight.grad.clone()))

        assert results[0][0] == pytest.approx(results[1][0], rel=1e-5)
        assert torch.allclose(results[0][1], results[1][1], atol=1e-6)

    def test_chunked_loss_without_gradients(self, monkeypatch):
        monkeypatch.setattr(gpt, "LOSS_CHUNK_ELEMENTS", 5 * 200)
        model = GPTLanguageModel(make_config()).eval()
        tokens = torch.randint(0, 200, (2, 16))

        with torch.no_grad():
            full = model(tokens, tokens)[1]
            chunked = model(tokens, tokens, return_logits=False)[1]

        assert chunked.item() == pytest.approx(full.item(), rel=1e-5)

    def test_label_smoothing_changes_loss(self):
        model = GPTLanguageModel(make_config()).eval()
        tokens = torch.randint(0, 200, (2, 16))

        plain = model(tokens, tokens)[1]
        smoothed = model(tokens, tokens, label_smoothing=0.1)[1]

        assert not torch.allclose(plain, smoothed)


class TestMixtureOfExperts:
    def test_uniform_router_has_unit_balance_loss(self):
        config = make_config(load_balancing_loss_weight=0.01, **MOE)
        moe = MixtureOfExperts(config)
        torch.nn.init.zeros_(moe.router.weight)

        output, aux_loss = moe(torch.randn(2, 8, 64))

        assert output.shape == (2, 8, 64)
        assert aux_loss.item() == pytest.approx(0.01, rel=1e-4)

    def test_collapsed_router_is_penalised(self):
        """Sending every token to the same experts must cost more than uniform routing."""
        config = make_config(load_balancing_loss_weight=1.0, **MOE)
        moe = MixtureOfExperts(config)
        with torch.no_grad():
            moe.router.weight.zero_()
            moe.router.weight[0] = 5.0
        x = torch.ones(2, 8, 64)

        _, aux_loss = moe(x)

        assert aux_loss.item() > 1.5

    def test_output_is_gate_weighted_sum_of_selected_experts(self):
        config = make_config(**MOE)
        moe = MixtureOfExperts(config).eval()
        x = torch.randn(1, 3, 64)

        output, _ = moe(x)

        probs = torch.softmax(moe.router(x[0]), dim=-1)
        top_probs, top_idx = probs.topk(2, dim=-1)
        gates = top_probs / top_probs.sum(dim=-1, keepdim=True)
        for token in range(3):
            expected = sum(
                gates[token, slot] * moe.experts[int(top_idx[token, slot])](x[0, token])
                for slot in range(2)
            )
            assert torch.allclose(output[0, token], expected, atol=1e-5)

    def test_router_and_experts_receive_gradients(self):
        model = GPTLanguageModel(make_config(**MOE))
        tokens = torch.randint(0, 200, (4, 16))

        _, loss = model(tokens, tokens)
        loss.backward()

        feed_forward = model.blocks[0].feed_forward
        assert feed_forward.router.weight.grad.abs().sum() > 0
        assert any(
            expert.gate_proj.weight.grad is not None
            and expert.gate_proj.weight.grad.abs().sum() > 0
            for expert in feed_forward.experts
        )


class TestLlamaCompatibility:
    def test_without_qk_norm_only_llama_parameters_remain(self):
        """QK-norm is the one thing a Llama does not have."""
        with_norm = GPTLanguageModel(make_config())
        without = GPTLanguageModel(make_config(qk_norm=False))

        extra = set(with_norm.state_dict()) - set(without.state_dict())
        assert extra == {
            f"blocks.{layer}.attention.{name}_norm.weight"
            for layer in range(3)
            for name in "qk"
        }

    def test_qk_norm_changes_the_function(self):
        tokens = torch.randint(0, 200, (1, 12))
        logits = []
        for qk_norm in (True, False):
            torch.manual_seed(0)
            model = GPTLanguageModel(make_config(qk_norm=qk_norm)).eval()
            randomize(model)
            with torch.no_grad():
                logits.append(model(tokens)[0])

        assert not torch.allclose(logits[0], logits[1], atol=1e-3)


class TestPublishedShapes:
    """What a published model may have that the models trained here do not."""

    def test_query_key_and_value_biases_are_counted(self):
        config = make_config(qk_norm=False, qkv_bias=True)
        model = GPTLanguageModel(config)

        biases = [name for name, _ in model.named_parameters() if name.endswith("bias")]
        assert len(biases) == 3 * config.n_layer
        assert all("attention" in name for name in biases)
        counted = config.parameter_count()["total"]
        assert sum(p.numel() for p in model.parameters()) == counted

    def test_the_output_projection_can_be_a_table_of_its_own(self):
        config = make_config(tie_embeddings=False)
        model = GPTLanguageModel(config)
        tokens = torch.randint(0, 200, (2, 16))

        _, loss = model(tokens, tokens)
        loss.backward()

        assert model.lm_head.weight is not model.token_embedding.weight
        counted = config.parameter_count()["total"]
        assert sum(p.numel() for p in model.parameters()) == counted
        assert loss.item() == pytest.approx(math.log(200), abs=0.15)
        for table in (model.lm_head, model.token_embedding):
            assert table.weight.grad.abs().sum() > 0

    def test_the_rotary_base_changes_the_function(self):
        tokens = torch.randint(0, 200, (1, 12))
        logits = []
        for rope_base in (10000.0, 1000000.0):
            torch.manual_seed(0)
            model = GPTLanguageModel(make_config(rope_base=rope_base)).eval()
            randomize(model)
            with torch.no_grad():
                logits.append(model(tokens)[0])

        assert not torch.allclose(logits[0], logits[1], atol=1e-3)


class TestAttentionScoreClipping:
    """Without QK-norm nothing bounds the attention scores; training clips them."""

    def model(self, **overrides) -> GPTLanguageModel:
        model = GPTLanguageModel(make_config(qk_norm=False, **overrides)).train()
        randomize(model)
        model.record_attention_scores()
        return model

    def scores(self, model: GPTLanguageModel, tokens: torch.Tensor) -> torch.Tensor:
        """Every block's largest score per head, measured by one training pass."""
        model(tokens)
        return torch.stack([b.attention.largest_score.clone() for b in model.blocks])

    def test_the_largest_score_of_each_head_is_recorded(self):
        model = self.model(n_kv_head=4)
        tokens = torch.randint(0, 200, (2, 24))
        attention = model.blocks[0].attention

        recorded = self.scores(model, tokens)[0]

        x = model.blocks[0].attention_norm(model.token_embedding(tokens[:1]))
        q = attention.q_proj(x).view(1, 24, 4, 16).transpose(1, 2)
        k = attention.k_proj(x).view(1, 24, 4, 16).transpose(1, 2)
        expected = attention.rope(q) @ attention.rope(k).transpose(-1, -2) / 4.0
        expected = expected.masked_fill(~torch.ones(24, 24, dtype=torch.bool).tril(), 0)
        assert torch.allclose(recorded, expected.abs().amax(dim=(0, 2, 3)), rtol=1e-4)
        assert model.largest_attention_score() == pytest.approx(
            max(float(b.attention.largest_score.max()) for b in model.blocks)
        )

    def test_a_head_over_the_limit_is_brought_back_to_it(self):
        model = self.model(n_kv_head=4)
        tokens = torch.randint(0, 200, (2, 24))
        before = self.scores(model, tokens)[0]
        limit = float(before.median())

        model.clip_attention_scores(limit)

        after = self.scores(model, tokens)[0]
        assert (before > limit).any() and (before < limit).any()
        assert torch.allclose(after, before.clamp(max=limit), rtol=1e-4)

    def test_biases_are_scaled_with_their_weights(self):
        model = self.model(n_kv_head=4, qkv_bias=True)
        for block in model.blocks:
            for projection in (block.attention.q_proj, block.attention.k_proj):
                torch.nn.init.normal_(projection.bias, std=0.5)
        tokens = torch.randint(0, 200, (2, 24))
        before = self.scores(model, tokens)[0]
        limit = float(before.median())

        model.clip_attention_scores(limit)

        after = self.scores(model, tokens)[0]
        assert torch.allclose(after, before.clamp(max=limit), rtol=1e-4)

    def test_heads_that_share_keys_all_end_up_under_the_limit(self):
        model = self.model(n_kv_head=2)
        tokens = torch.randint(0, 200, (2, 24))
        before = self.scores(model, tokens)[0]
        limit = 0.5 * float(before.min())

        model.clip_attention_scores(limit)

        after = self.scores(model, tokens)[0]
        assert float(after.max()) == pytest.approx(limit, rel=1e-4)
        assert (after <= limit * (1 + 1e-4)).all()

    def test_scores_under_the_limit_leave_the_weights_alone(self):
        model = self.model()
        self.scores(model, torch.randint(0, 200, (2, 24)))
        weights = model.blocks[0].attention.q_proj.weight.clone()

        model.clip_attention_scores(1e9)

        assert torch.equal(model.blocks[0].attention.q_proj.weight, weights)

    def test_nothing_is_recorded_unasked_or_outside_training(self):
        tokens = torch.randint(0, 200, (2, 24))
        unasked = GPTLanguageModel(make_config(qk_norm=False)).train()
        evaluating = self.model().eval()

        unasked(tokens)
        evaluating(tokens)

        assert unasked.largest_attention_score() == 0.0
        assert evaluating.largest_attention_score() == 0.0


class TestBackwardByBlock:
    """One block's gradients at a time, and still those of back-propagation."""

    def batches(self) -> list:
        return [
            (torch.randint(0, 200, (2, 16)), torch.randint(0, 200, (2, 16)))
            for _ in range(2)
        ]

    def gradients(self, model: GPTLanguageModel) -> dict:
        return {
            name: None if parameter.grad is None else parameter.grad.clone()
            for name, parameter in model.named_parameters()
        }

    @pytest.mark.parametrize("overrides", [{}, MOE, {"qk_norm": False}])
    def test_gradients_are_those_of_ordinary_backpropagation(self, overrides):
        model = GPTLanguageModel(make_config(**overrides)).train()
        randomize(model)
        batches = self.batches()
        losses = [
            model(x, y, label_smoothing=0.1, return_logits=False)[1] for x, y in batches
        ]
        expected_loss = sum(losses) / len(losses)
        expected_loss.backward()
        expected = self.gradients(model)
        model.zero_grad()

        loss = model.backward_by_block(batches, lambda block: None, label_smoothing=0.1)

        assert loss.item() == pytest.approx(expected_loss.item(), rel=1e-5)
        for name, gradient in self.gradients(model).items():
            if expected[name] is None:
                assert gradient is None, name
            else:
                assert torch.allclose(gradient, expected[name], rtol=1e-4, atol=1e-6), (
                    name
                )

    def test_blocks_are_handed_over_last_first_holding_only_their_own_gradients(self):
        model = GPTLanguageModel(make_config()).train()
        order, holding = [], []

        def update(block):
            order.append(list(model.blocks).index(block))
            holding.append(
                [
                    index
                    for index, other in enumerate(model.blocks)
                    if other.attention.q_proj.weight.grad is not None
                ]
            )
            for parameter in block.parameters():
                parameter.grad = None

        model.backward_by_block(self.batches(), update)

        assert order == [2, 1, 0]
        assert holding == [[2], [1], [0]]
        assert model.token_embedding.weight.grad is not None

    def test_the_pass_can_stop_above_frozen_blocks(self):
        model = GPTLanguageModel(make_config()).train()
        randomize(model)
        batches = self.batches()
        losses = [model(x, y, return_logits=False)[1] for x, y in batches]
        (sum(losses) / len(losses)).backward()
        expected = self.gradients(model)
        model.zero_grad()

        model.backward_by_block(batches, lambda block: None, first_block=1)

        gradients = self.gradients(model)
        for name, gradient in gradients.items():
            if name.startswith("blocks.0."):
                assert gradient is None, name
            elif name.startswith("blocks."):
                assert torch.allclose(gradient, expected[name], rtol=1e-4, atol=1e-6), (
                    name
                )
        # The embedding is left with what the output projection gives it
        model.zero_grad()
        with torch.no_grad():
            hidden = [model._hidden_states(x)[0] for x, _ in batches]
        output_losses = [
            torch.nn.functional.cross_entropy(
                model.lm_head(h).flatten(0, 1), y.flatten()
            )
            for h, (_, y) in zip(hidden, batches, strict=True)
        ]
        (sum(output_losses) / len(output_losses)).backward()
        assert torch.allclose(
            gradients["token_embedding.weight"],
            model.token_embedding.weight.grad,
            rtol=1e-4,
            atol=1e-6,
        )

    def test_a_loss_that_is_not_finite_updates_nothing(self):
        model = GPTLanguageModel(make_config()).train()
        with torch.no_grad():
            model.norm.weight.fill_(float("nan"))
        updated = []

        loss = model.backward_by_block(self.batches(), updated.append)

        assert not torch.isfinite(loss)
        assert updated == []

    def test_dropout_is_refused(self):
        """A block runs twice, and would drop other activations the second time."""
        model = GPTLanguageModel(make_config(dropout=0.1)).train()

        with pytest.raises(ValueError, match="dropout"):
            model.backward_by_block(self.batches(), lambda block: None)


class TestCheckpointVersioning:
    def test_round_trip(self):
        config = make_config()
        model = GPTLanguageModel(config)
        other = GPTLanguageModel(config)

        other.load_state_dict(model.state_dict())

        assert torch.equal(other.token_embedding.weight, model.token_embedding.weight)

    def test_unversioned_language_model_checkpoint_is_rejected(self):
        model = GPTLanguageModel(make_config())
        state = {k: v for k, v in model.state_dict().items() if k != "arch_version"}

        with pytest.raises(RuntimeError, match="architecture version"):
            model.load_state_dict(state)


class TestStrictConfig:
    def test_unknown_constructor_field_raises(self):
        with pytest.raises(TypeError, match="n_layers"):
            Config(n_layers=4, device="cpu")

    def test_unknown_attribute_assignment_raises(self):
        config = make_config()
        with pytest.raises(AttributeError):
            config.drop_out = 0.5

    def test_construction_has_no_global_side_effects(self):
        root = logging.getLogger()
        handlers_before = list(root.handlers)
        torch.manual_seed(123)
        expected = torch.rand(1)

        torch.manual_seed(123)
        make_config()

        assert torch.equal(torch.rand(1), expected)
        assert root.handlers == handlers_before

    def test_seed_everything_is_explicit(self):
        config = make_config(seed=7)
        config.seed_everything()
        first = torch.rand(1)
        config.seed_everything()

        assert torch.equal(torch.rand(1), first)

    @pytest.mark.parametrize(
        "overrides",
        [
            dict(n_head=4, n_kv_head=3),
            dict(n_embd=60, n_head=4),
            dict(
                top_k_experts=9,
                **{k: v for k, v in MOE.items() if k != "top_k_experts"},
            ),
        ],
    )
    def test_invalid_shapes_raise(self, overrides):
        with pytest.raises(ValueError):
            make_config(**overrides)


class TestScaleLadder:
    @pytest.mark.parametrize(
        "config",
        [
            Config.scale_preset("2M", device="cpu"),
            Config.autocomplete_preset(device="cpu"),
            make_config(),
            make_config(**MOE),
            make_config(qk_norm=False),
        ],
        ids=["2M", "autocomplete", "tiny", "tiny-moe", "tiny-llama"],
    )
    def test_parameter_count_matches_real_model(self, config):
        model = GPTLanguageModel(config)

        assert config.parameter_count()["total"] == sum(
            p.numel() for p in model.parameters()
        )

    def test_every_rung_is_near_its_name(self):
        targets = {
            "2M": 2e6,
            "20M": 2e7,
            "200M": 2e8,
            "2B": 2e9,
            "7B": 7e9,
            "20B": 2e10,
            "200B": 2e11,
            "2T": 2e12,
        }
        assert set(targets) == set(SCALE_LADDER)

        for name, target in targets.items():
            total = Config.scale_preset(name, device="cpu").parameter_count()["total"]
            assert 0.85 * target <= total <= 1.15 * target, f"{name}: {total:,}"

    def test_expert_rungs_run_a_fraction_of_their_parameters(self):
        for name in ("200B", "2T"):
            counts = Config.scale_preset(name, device="cpu").parameter_count()
            assert counts["active"] < 0.15 * counts["total"]

    def test_unknown_rung_raises(self):
        with pytest.raises(ValueError):
            Config.scale_preset("3M")


class TestOnnxExport:
    def test_exported_model_matches_torch_at_several_lengths(self, tmp_path):
        ort = pytest.importorskip("onnxruntime")
        pytest.importorskip("onnx")
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from export_autocomplete_onnx import export_to_onnx

        config = make_config()
        model = GPTLanguageModel(config).eval()
        randomize(model)
        checkpoint = tmp_path / "model.pth"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": config.to_dict(),
                "vocab_size": 200,
            },
            checkpoint,
        )

        onnx_path = export_to_onnx(checkpoint, tmp_path / "onnx", quantize=False)

        session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        for seq_len in (5, 32):
            tokens = torch.randint(0, 200, (1, seq_len))
            with torch.no_grad():
                expected = model(tokens)[0].numpy()
            actual = session.run(None, {"input_ids": tokens.numpy()})[0]
            assert abs(actual - expected).max() < 1e-3
