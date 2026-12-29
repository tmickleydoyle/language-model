"""Tests for the memory-mapped data pipeline and the step-based training loop."""

import json
import shutil

import numpy as np
import pytest
import torch

from language_model.config import Config
from language_model.data.token_dataset import (
    TokenDataset,
    TokenFileWriter,
    token_dtype,
    write_meta,
    write_window_starts,
)
from language_model.training import lm_trainer, muon
from language_model.training.lm_trainer import (
    TrainConfig,
    archive_incompatible_best_model,
    check_memory,
    cosine_lr,
    estimate_memory,
    find_resume_checkpoint,
    resolve_precision,
    train,
)

VOCAB = 64
BLOCK = 16


def write_split(data_dir, name: str, tokens: list) -> None:
    with TokenFileWriter(data_dir / f"{name}.bin", VOCAB) as writer:
        writer.write(tokens)


@pytest.fixture
def data_dir(tmp_path):
    """A learnable corpus: the sequence 0..VOCAB-1 repeated."""
    directory = tmp_path / "data"
    directory.mkdir()
    pattern = list(range(VOCAB))
    write_split(directory, "train", pattern * 40)
    write_split(directory, "val", pattern * 8)
    write_meta(directory, VOCAB, {"train": VOCAB * 40, "val": VOCAB * 8})
    return directory


def model_config(**overrides) -> Config:
    fields = dict(
        vocab_size=VOCAB,
        n_embd=32,
        n_head=2,
        n_kv_head=1,
        n_layer=2,
        block_size=BLOCK,
        dropout=0.0,
        device="cpu",
    )
    fields.update(overrides)
    return Config(**fields)


def train_config(data_dir, output_dir, **overrides) -> TrainConfig:
    fields = dict(
        data_dir=str(data_dir),
        output_dir=str(output_dir),
        max_steps=6,
        batch_size=4,
        grad_accum_steps=2,
        muon_lr=2e-2,
        adamw_lr=1e-2,
        eval_interval=3,
        eval_batches=2,
        checkpoint_interval=3,
        log_interval=3,
    )
    fields.update(overrides)
    return TrainConfig(**fields)


def test_completion_resume_checks_same_length_masks(data_dir, tmp_path):
    sizes = {"train": VOCAB * 40, "val": VOCAB * 8}
    write_meta(data_dir, VOCAB, sizes, target_mask=True)
    for split, size in sizes.items():
        (data_dir / f"{split}.mask").write_bytes(bytes([0, 1]) * (size // 2))
    cfg = train_config(
        data_dir,
        tmp_path / "out",
        max_steps=2,
        update_by_block=True,
        grad_accum_steps=1,
    )
    result = train(model_config(), cfg)
    assert np.isfinite(result["best_val_loss"])
    cfg.max_steps = 3
    assert train(model_config(), cfg)["steps"] == 3
    (data_dir / "train.mask").write_bytes(bytes([1, 0]) * (sizes["train"] // 2))
    cfg.max_steps = 4
    with pytest.raises(ValueError, match="mask changed"):
        train(model_config(), cfg)


class TestTokenDataset:
    def test_token_dtype_grows_with_vocabulary(self):
        assert token_dtype(16000) == np.uint16
        assert token_dtype(65536) == np.uint16
        assert token_dtype(65537) == np.uint32

    def test_writer_appends_and_counts(self, tmp_path):
        with TokenFileWriter(tmp_path / "x.bin", VOCAB) as writer:
            writer.write([1, 2, 3])
            writer.write([])
            writer.write([4, 5])

        assert writer.count == 5
        assert np.fromfile(tmp_path / "x.bin", dtype=np.uint16).tolist() == [
            1,
            2,
            3,
            4,
            5,
        ]

    def test_batches_are_shifted_windows(self, data_dir):
        dataset = TokenDataset(data_dir, "train", BLOCK)

        x, y = dataset.get_batch(8, "cpu")

        assert x.shape == y.shape == (8, BLOCK)
        assert x.dtype == y.dtype == torch.long
        assert torch.equal(x[:, 1:], y[:, :-1])
        assert torch.equal(y, (x + 1) % VOCAB)

    def test_seeded_generator_gives_fixed_batches(self, data_dir):
        dataset = TokenDataset(data_dir, "val", BLOCK)

        first = dataset.get_batch(4, "cpu", torch.Generator().manual_seed(3))
        second = dataset.get_batch(4, "cpu", torch.Generator().manual_seed(3))

        assert torch.equal(first[0], second[0])

    def test_last_window_is_reachable_and_in_bounds(self, data_dir):
        dataset = TokenDataset(data_dir, "val", BLOCK)

        assert len(dataset) == VOCAB * 8 - BLOCK
        assert dataset.tokens[len(dataset) - 1 + BLOCK] == VOCAB - 1

    def test_truncated_file_is_rejected(self, data_dir):
        write_split(data_dir, "val", list(range(VOCAB)))

        with pytest.raises(ValueError, match="truncated or stale"):
            TokenDataset(data_dir, "val", BLOCK)

    def test_split_shorter_than_block_is_rejected(self, data_dir):
        with pytest.raises(ValueError, match="too few"):
            TokenDataset(data_dir, "val", VOCAB * 8)


class TestWindowStarts:
    COUNTS = {"train": VOCAB * 40, "val": VOCAB * 8}

    def index(self, data_dir, train_starts, recorded=None) -> None:
        write_window_starts(data_dir, "train", train_starts)
        write_window_starts(data_dir, "val", [0])
        counts = {
            "train": len(train_starts) if recorded is None else recorded,
            "val": 1,
        }
        write_meta(data_dir, VOCAB, self.COUNTS, window_starts=counts)

    def test_windows_begin_only_at_recorded_starts(self, data_dir):
        self.index(data_dir, [0, 5, 70])
        dataset = TokenDataset(data_dir, "train", BLOCK)

        x, y = dataset.get_batch(64, "cpu")

        assert len(dataset) == 3
        assert set(x[:, 0].tolist()) == {0, 5, 70 % VOCAB}
        assert torch.equal(y, (x + 1) % VOCAB)

    def test_a_start_too_close_to_the_end_is_left_out(self, data_dir):
        last = VOCAB * 40 - BLOCK - 1
        self.index(data_dir, [0, last, last + 1])

        dataset = TokenDataset(data_dir, "train", BLOCK)

        assert dataset.starts.tolist() == [0, last]
        assert dataset.tokens[last + BLOCK] == VOCAB - 1

    def test_stale_index_is_rejected(self, data_dir):
        self.index(data_dir, [0, 5], recorded=3)

        with pytest.raises(ValueError, match="window starts"):
            TokenDataset(data_dir, "train", BLOCK)

    def test_training_reads_indexed_data(self, data_dir, tmp_path):
        self.index(data_dir, list(range(0, VOCAB * 40 - BLOCK - 1, VOCAB)))

        summary = train(model_config(), train_config(data_dir, tmp_path / "run"))

        assert np.isfinite(summary["best_val_loss"])


class TestSchedulesAndPrecision:
    def test_cosine_lr(self):
        assert cosine_lr(0, 10, 100, 1.0, 0.1) == 0.0
        assert cosine_lr(5, 10, 100, 1.0, 0.1) == pytest.approx(0.5)
        assert cosine_lr(10, 10, 100, 1.0, 0.1) == pytest.approx(1.0)
        assert cosine_lr(100, 10, 100, 1.0, 0.1) == pytest.approx(0.1)

    def test_resolve_precision(self):
        assert resolve_precision("auto", "cpu") is None
        assert resolve_precision("auto", "mps") is None
        assert resolve_precision("fp32", "cuda") is None
        assert resolve_precision("bf16", "cpu") is torch.bfloat16
        assert resolve_precision("fp16", "cuda") is torch.float16
        with pytest.raises(ValueError):
            resolve_precision("fp8", "cpu")


class TestMemoryCheck:
    def estimate(self, tmp_path, config: Config, **overrides) -> int:
        return estimate_memory(config, train_config(tmp_path, tmp_path, **overrides))

    def test_estimate_follows_what_a_step_holds(self, tmp_path):
        base = self.estimate(tmp_path, model_config())

        assert self.estimate(tmp_path, model_config(), batch_size=8) > base
        assert self.estimate(tmp_path, model_config(block_size=64)) > base
        assert self.estimate(tmp_path, model_config(n_layer=6)) > base
        assert self.estimate(tmp_path, model_config(gradient_checkpointing=True)) < base
        assert self.estimate(tmp_path, model_config(), chunked_loss=False) == base

    def test_estimate_is_close_to_a_measured_run(self, tmp_path):
        """The 19M preset at 16 x 512 tokens peaked at 3.2 GiB above the interpreter."""
        config = Config.autocomplete_preset(device="cpu")

        estimate = self.estimate(tmp_path, config, batch_size=16) / 2**30

        assert estimate == pytest.approx(3.2, rel=0.15)

    @pytest.mark.parametrize(
        "scale, vocab_size, settings, measured",
        [
            ("200M", 32000, dict(batch_size=2), 7.0),
            ("200M", 32000, dict(batch_size=2, update_by_block=True), 2.7),
            (
                "200M",
                32000,
                dict(batch_size=1, grad_accum_steps=8, update_by_block=True),
                2.9,
            ),
            (
                "200M",
                32000,
                dict(batch_size=1, block_size=2048, update_by_block=True),
                3.2,
            ),
            (
                "200M",
                32000,
                dict(batch_size=2, update_by_block=True, block_window=4),
                2.15,
            ),
            (
                "2B",
                54656,
                dict(batch_size=1, block_size=1024, update_by_block=True),
                17.8,
            ),
            (
                "2B",
                54656,
                dict(
                    batch_size=1, block_size=1024, update_by_block=True, block_window=8
                ),
                13.6,
            ),
        ],
    )
    def test_estimates_are_close_to_measured_runs_of_large_models(
        self, tmp_path, scale, vocab_size, settings, measured
    ):
        """Peaks in GiB above the interpreter, of runs on a CPU without QK-norm."""
        config = Config.scale_preset(scale, device="cpu")
        config.vocab_size, config.qk_norm = vocab_size, False
        config.block_size = settings.pop("block_size", 512)

        estimate = self.estimate(tmp_path, config, **settings) / 2**30

        assert estimate == pytest.approx(measured, rel=0.15)

    def test_updating_by_block_needs_less(self, tmp_path):
        config = Config.scale_preset("200M", device="cpu")
        usual = self.estimate(tmp_path, config)

        by_block = self.estimate(tmp_path, config, update_by_block=True)
        more_batches = self.estimate(
            tmp_path, config, update_by_block=True, grad_accum_steps=8
        )

        a_quarter = self.estimate(
            tmp_path, config, update_by_block=True, block_window=4
        )

        assert by_block < 0.7 * usual
        # What the blocks were given is kept for every batch of the update
        assert by_block < more_batches < usual
        # Twelve of the sixteen blocks are frozen, and have no momentum
        counts = config.parameter_count()
        block = (counts["total"] - counts["embedding"]) // config.n_layer
        assert by_block - a_quarter == 12 * block * 4

    def test_a_run_that_does_not_fit_is_refused(self, data_dir, tmp_path, monkeypatch):
        monkeypatch.setattr(lm_trainer, "physical_memory", lambda: 2**20)

        with pytest.raises(ValueError, match="needs about"):
            train(model_config(), train_config(data_dir, tmp_path / "run"))
        assert not (tmp_path / "run").exists()

    def test_the_check_can_be_turned_off_and_skips_cuda(
        self, data_dir, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(lm_trainer, "physical_memory", lambda: 2**20)
        unchecked = train_config(data_dir, tmp_path / "run", max_memory_fraction=0.0)

        summary = train(model_config(), unchecked)
        check_memory(
            model_config(), train_config(data_dir, tmp_path), torch.device("cuda")
        )

        assert summary["steps"] == 6


class TestMuonBatching:
    @pytest.mark.parametrize("shape", [(24, 24), (8, 24), (24, 8)])
    def test_batched_orthogonalization_matches_one_at_a_time(self, shape):
        matrices = torch.randn(5, *shape)

        batched = muon.newtonschulz5(matrices)

        for matrix, result in zip(matrices, batched, strict=False):
            assert torch.allclose(muon.newtonschulz5(matrix), result, atol=1e-5)
        # Singular values are pushed towards 1
        assert torch.linalg.svdvals(batched).mean().item() == pytest.approx(
            1.0, abs=0.2
        )

    def test_step_is_independent_of_batch_limit(self, monkeypatch):
        """Splitting same-shape matrices across calls must not change the update."""
        results = []
        for limit in (muon.NS_BATCH_ELEMENTS, 1):
            monkeypatch.setattr(muon, "NS_BATCH_ELEMENTS", limit)
            torch.manual_seed(0)
            layers = torch.nn.ModuleList(
                torch.nn.Linear(16, 12, bias=False) for _ in range(4)
            )
            optimizer = muon.Muon(list(layers.parameters()), [], lr=0.1)
            for _ in range(2):
                loss = sum(layer(torch.ones(3, 16)).pow(2).sum() for layer in layers)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
            results.append([layer.weight.detach().clone() for layer in layers])

        for whole, split in zip(*results, strict=False):
            assert torch.allclose(whole, split, atol=1e-6)


class TestMuonState:
    def optimizer(self) -> tuple:
        torch.manual_seed(0)
        layers = torch.nn.ModuleList(
            torch.nn.Linear(8, 6, bias=False) for _ in range(2)
        )
        gain = torch.nn.Parameter(torch.ones(6))
        optimizer = muon.Muon(list(layers.parameters()), [gain], lr=0.1, adamw_lr=0.1)
        return optimizer, layers, gain

    def backward(self, layers, gain) -> None:
        sum(
            (layer(torch.ones(3, 8)) * gain).pow(2).sum() for layer in layers
        ).backward()

    def test_matrices_can_be_stepped_before_the_rest(self):
        results = []
        for matrices_first in (False, True):
            optimizer, layers, gain = self.optimizer()
            for _ in range(2):
                self.backward(layers, gain)
                if matrices_first:
                    optimizer.step_matrices()
                    assert all(p.grad is None for p in layers.parameters())
                    assert gain.grad is not None
                optimizer.step()
                optimizer.zero_grad()
            assert optimizer.adamw_step == 2
            results.append([p.detach().clone() for p in (*layers.parameters(), gain)])

        for whole, split in zip(*results, strict=True):
            assert torch.equal(whole, split)

    def test_state_is_saved_without_copies_and_loaded_as_copies(self):
        """The state of a large model is as large as the model."""
        optimizer, layers, gain = self.optimizer()
        self.backward(layers, gain)
        optimizer.step()

        state = optimizer.state_dict()
        other = self.optimizer()[0]
        other.load_state_dict(state)

        saved = [state["muon_buffers"][0], state["adamw_buffers"][0]["exp_avg"]]
        own = [
            optimizer.muon_state[optimizer.muon_params[0]],
            optimizer.adamw_state[gain]["exp_avg"],
        ]
        loaded = [
            other.muon_state[other.muon_params[0]],
            other.adamw_state[other.adamw_params[0]]["exp_avg"],
        ]
        for saved_buffer, own_buffer, loaded_buffer in zip(
            saved, own, loaded, strict=True
        ):
            assert saved_buffer is own_buffer
            assert torch.equal(loaded_buffer, saved_buffer)
            assert loaded_buffer.data_ptr() != saved_buffer.data_ptr()

    def test_frozen_matrices_lose_their_momentum(self):
        optimizer, layers, gain = self.optimizer()
        self.backward(layers, gain)
        optimizer.step()
        frozen, trained = optimizer.muon_params

        frozen.requires_grad_(False)
        optimizer.release_frozen()

        assert list(optimizer.muon_state) == [trained]


class TestUpdateByBlock:
    """The same training, with one block's gradients in memory at a time."""

    EXPERTS = dict(use_moe=True, num_experts=4, top_k_experts=2, ffn_dim=32)

    def final_weights(self, data_dir, output_dir, config, **settings) -> dict:
        # No clipping: by block, every block is clipped on its own
        train(config, train_config(data_dir, output_dir, grad_clip=1e9, **settings))
        saved = torch.load(output_dir / "latest_checkpoint.pth", weights_only=True)
        return saved["model_state_dict"]

    @pytest.mark.parametrize(
        "overrides", [{}, {"qk_norm": False}, {"tie_embeddings": False}, EXPERTS]
    )
    def test_trains_to_the_same_weights(self, data_dir, tmp_path, overrides):
        config = model_config(**overrides)
        usual = self.final_weights(data_dir, tmp_path / "usual", config)

        by_block = self.final_weights(
            data_dir, tmp_path / "by_block", config, update_by_block=True
        )

        for name, weights in usual.items():
            assert torch.allclose(by_block[name], weights, atol=1e-5), name

    def test_the_window_of_trained_blocks_moves_down_and_starts_again(self):
        cfg = train_config("data", "run", block_window=2, block_window_updates=3)

        windows = [lm_trainer.trained_blocks(step, 5, cfg) for step in (0, 2, 3, 6, 9)]

        assert windows == [(3, 5), (3, 5), (1, 3), (0, 1), (3, 5)]
        assert lm_trainer.trained_blocks(7, 5, train_config("data", "run")) == (0, 5)

    def test_blocks_outside_the_window_are_frozen_and_hold_no_state(
        self, data_dir, tmp_path
    ):
        torch.manual_seed(TrainConfig(data_dir="", output_dir="").seed)
        fresh = lm_trainer.GPTLanguageModel(model_config()).state_dict()
        window = dict(update_by_block=True, block_window=1, block_window_updates=3)
        first, last = (f"blocks.{block}.attention.q_proj.weight" for block in (0, 1))

        def after(steps: int) -> dict:
            train(
                model_config(),
                train_config(data_dir, tmp_path / "run", max_steps=steps, **window),
            )
            return torch.load(
                tmp_path / "run" / "latest_checkpoint.pth", weights_only=True
            )

        saved = after(3)
        assert torch.equal(saved["model_state_dict"][first], fresh[first])
        assert not torch.equal(saved["model_state_dict"][last], fresh[last])
        # Momentum for the seven matrices of the block that was trained
        assert len(saved["optimizer_state_dict"]["muon_buffers"]) == 7

        resumed = after(6)
        assert not torch.equal(resumed["model_state_dict"][first], fresh[first])
        assert torch.equal(
            resumed["model_state_dict"][last], saved["model_state_dict"][last]
        )
        assert len(resumed["optimizer_state_dict"]["muon_buffers"]) == 7

    def test_a_window_needs_updating_by_block(self, data_dir, tmp_path):
        with pytest.raises(ValueError, match="update_by_block"):
            train(
                model_config(), train_config(data_dir, tmp_path / "run", block_window=1)
            )

    def test_one_block_has_gradients_at_a_time(self, data_dir, tmp_path, monkeypatch):
        held = []
        step_matrices = muon.Muon.step_matrices

        def counting(optimizer):
            held.append(sum(p.grad is not None for p in optimizer.muon_params))
            step_matrices(optimizer)

        monkeypatch.setattr(muon.Muon, "step_matrices", counting)
        settings = train_config(
            data_dir, tmp_path / "run", update_by_block=True, max_steps=2
        )

        train(model_config(), settings)

        # Two updates of two blocks: the queries, keys, values and outputs of
        # one block, and the three matrices of its feed-forward layer
        assert held == [7] * 4

    def test_each_block_is_clipped_on_its_own(self, data_dir, tmp_path, monkeypatch):
        clipped = []
        clip = torch.nn.utils.clip_grad_norm_

        def recording(parameters, max_norm):
            parameters = list(parameters)
            clipped.append(len(parameters))
            return clip(parameters, max_norm)

        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", recording)
        settings = train_config(
            data_dir, tmp_path / "run", update_by_block=True, max_steps=1
        )

        train(model_config(), settings)

        # The 11 parameters of each block, then what is left of the 24
        assert clipped == [11, 11, 24]

    def test_experts_and_bf16(self, data_dir, tmp_path):
        settings = train_config(
            data_dir, tmp_path / "run", update_by_block=True, precision="bf16"
        )

        summary = train(model_config(**self.EXPERTS), settings)

        assert np.isfinite(summary["best_val_loss"])

    @pytest.mark.parametrize(
        "settings, message",
        [({"compile": True}, "compile"), ({"precision": "fp16"}, "fp16")],
    )
    def test_what_it_cannot_be_combined_with_is_refused(
        self, data_dir, tmp_path, settings, message
    ):
        refused = train_config(
            data_dir, tmp_path / "run", update_by_block=True, **settings
        )

        with pytest.raises(ValueError, match=message):
            train(model_config(), refused)
        assert not (tmp_path / "run").exists()

    def test_several_processes_are_refused(self, data_dir, tmp_path, monkeypatch):
        monkeypatch.setenv("WORLD_SIZE", "2")
        refused = train_config(data_dir, tmp_path / "run", update_by_block=True)

        with pytest.raises(ValueError, match="one process"):
            train(model_config(), refused)


class TestAttentionScoreLimit:
    def clips(self, data_dir, tmp_path, monkeypatch, config, **settings) -> list:
        """The limits a run clipped its attention scores to, one per update."""
        limits = []
        monkeypatch.setattr(
            lm_trainer.GPTLanguageModel,
            "clip_attention_scores",
            lambda model, max_score: limits.append(max_score),
        )
        train(config, train_config(data_dir, tmp_path / "run", **settings))
        return limits

    def test_a_model_without_qk_norm_is_clipped_after_every_update(
        self, data_dir, tmp_path, monkeypatch
    ):
        limits = self.clips(
            data_dir, tmp_path, monkeypatch, model_config(qk_norm=False)
        )

        assert limits == [100.0] * 6

    def test_qk_norm_needs_no_clipping(self, data_dir, tmp_path, monkeypatch):
        assert self.clips(data_dir, tmp_path, monkeypatch, model_config()) == []

    def test_the_limit_can_be_turned_off(self, data_dir, tmp_path, monkeypatch):
        limits = self.clips(
            data_dir,
            tmp_path,
            monkeypatch,
            model_config(qk_norm=False),
            max_attention_score=0.0,
        )

        assert limits == []

    def test_a_model_trained_without_the_limit_is_not_scaled_back(
        self, data_dir, tmp_path
    ):
        """A published model has scores in the hundreds, and needs them."""
        config = model_config(qk_norm=False)
        published = lm_trainer.GPTLanguageModel(config)
        with torch.no_grad():
            for layer in published.attention_layers():
                layer.q_proj.weight.mul_(100)
                layer.k_proj.weight.mul_(100)
        source = tmp_path / "published.pth"
        torch.save({"model_state_dict": published.state_dict()}, source)

        with pytest.raises(ValueError, match="max_attention_score"):
            train(
                config, train_config(data_dir, tmp_path / "run"), init_from=str(source)
            )
        unlimited = train_config(data_dir, tmp_path / "run", max_attention_score=0.0)
        summary = train(config, unlimited, init_from=str(source))
        assert summary["steps"] == 6

    def test_scores_stay_near_the_limit(self, data_dir, tmp_path):
        """What is recorded is one update past the last clip, so a little over."""
        seen = []

        train(
            model_config(qk_norm=False),
            train_config(
                data_dir, tmp_path / "run", max_steps=40, max_attention_score=2.0
            ),
            on_eval=lambda model, step, metrics: seen.append(
                model.largest_attention_score()
            ),
        )

        assert seen and 0.0 < max(seen) < 3.0


class TestTrain:
    def test_learns_and_writes_artifacts(self, data_dir, tmp_path):
        output_dir = tmp_path / "run"
        seen = []

        summary = train(
            model_config(),
            train_config(data_dir, output_dir, max_steps=60, eval_interval=20),
            on_eval=lambda model, step, metrics: seen.append(step),
        )

        losses = [entry["loss"] for entry in summary["history"]]
        assert seen == [20, 40, 60]
        assert losses[-1] < losses[0] < np.log(VOCAB) + 0.5
        assert losses[-1] < 0.5 * np.log(VOCAB)
        assert summary["best_val_loss"] == min(losses)
        for name in ("best_model.pth", "latest_checkpoint.pth", "metrics.json"):
            assert (output_dir / name).exists()
        assert not list(output_dir.glob("*.tmp"))
        assert json.loads((output_dir / "metrics.json").read_text())["steps"] == 60

    @pytest.mark.parametrize(
        "settings",
        [
            {},
            {"update_by_block": True},
            {"update_by_block": True, "block_window": 1, "block_window_updates": 2},
        ],
    )
    def test_resume_continues_exactly(self, data_dir, tmp_path, monkeypatch, settings):
        """Stopping at step 3 and resuming must reproduce an uninterrupted run."""
        original_save = lm_trainer.save_checkpoint

        def save_and_keep(path, payload):
            original_save(path, payload)
            if path.name == "latest_checkpoint.pth":
                shutil.copy(path, path.with_name(f"step_{payload['step']}.pth"))

        monkeypatch.setattr(lm_trainer, "save_checkpoint", save_and_keep)
        straight = tmp_path / "straight"
        train(model_config(), train_config(data_dir, straight, **settings))

        resumed = tmp_path / "resumed"
        train(
            model_config(),
            train_config(data_dir, resumed, **settings),
            resume=str(straight / "step_3.pth"),
        )

        expected = torch.load(straight / "latest_checkpoint.pth", weights_only=True)
        actual = torch.load(resumed / "latest_checkpoint.pth", weights_only=True)
        assert actual["step"] == expected["step"] == 6
        for key, value in expected["model_state_dict"].items():
            assert torch.equal(actual["model_state_dict"][key], value), key
        assert actual["history"] == expected["history"]

    def test_latest_checkpoint_is_picked_up_automatically(self, data_dir, tmp_path):
        output_dir = tmp_path / "run"
        train(model_config(), train_config(data_dir, output_dir, max_steps=3))

        summary = train(model_config(), train_config(data_dir, output_dir, max_steps=6))

        assert [entry["step"] for entry in summary["history"]] == [3, 6]

    def test_a_run_is_not_resumed_on_other_data(self, data_dir, tmp_path):
        output_dir = tmp_path / "run"
        train(model_config(), train_config(data_dir, output_dir, max_steps=3))

        longer = list(range(VOCAB)) * 41
        write_split(data_dir, "train", longer)
        write_meta(data_dir, VOCAB, {"train": len(longer), "val": VOCAB * 8})

        with pytest.raises(ValueError, match="other data"):
            train(model_config(), train_config(data_dir, output_dir, max_steps=6))

    def test_checkpoints_record_their_data_and_tokenizer(self, data_dir, tmp_path):
        write_meta(data_dir, VOCAB, {"train": VOCAB * 40, "val": VOCAB * 8}, "abc123")
        output_dir = tmp_path / "run"
        train(model_config(), train_config(data_dir, output_dir, max_steps=3))

        checkpoint = torch.load(output_dir / "best_model.pth", weights_only=True)

        assert TokenDataset(data_dir, "train", BLOCK).tokenizer_fingerprint == "abc123"
        assert checkpoint["tokenizer"] == "abc123"
        assert checkpoint["data_tokens"] == {"train": VOCAB * 40, "val": VOCAB * 8}

    def test_weights_from_another_tokenizer_are_refused(self, data_dir, tmp_path):
        counts = {"train": VOCAB * 40, "val": VOCAB * 8}
        write_meta(data_dir, VOCAB, counts, "first")
        first_dir = tmp_path / "first"
        train(model_config(), train_config(data_dir, first_dir, max_steps=3))

        write_meta(data_dir, VOCAB, counts, "second")

        with pytest.raises(ValueError, match="different tokenizer"):
            train(
                model_config(),
                train_config(data_dir, tmp_path / "second", max_steps=3),
                init_from=str(first_dir / "best_model.pth"),
            )
        with pytest.raises(ValueError, match="different tokenizer"):
            train(model_config(), train_config(data_dir, first_dir, max_steps=6))

    def test_a_checkpoint_that_carries_code_is_refused(self, data_dir, tmp_path):
        """A pickle can run anything when loaded; a checkpoint must not be able to."""
        import pickle

        marker = tmp_path / "ran"

        class Payload:
            def __reduce__(self):
                return (marker.write_text, ("code ran",))

        output_dir = tmp_path / "run"
        output_dir.mkdir()
        torch.save(
            {"config": {}, "bomb": Payload()}, output_dir / "latest_checkpoint.pth"
        )

        with pytest.raises(pickle.UnpicklingError):
            train(model_config(), train_config(data_dir, output_dir, max_steps=3))
        assert not marker.exists()

    def test_init_from_starts_a_fresh_run_with_the_given_weights(
        self, data_dir, tmp_path
    ):
        source = tmp_path / "source"
        train(model_config(), train_config(data_dir, source, max_steps=3))
        source_weights = torch.load(source / "latest_checkpoint.pth", weights_only=True)

        # Zero learning rates: whatever the new run saves is what it started from.
        summary = train(
            model_config(),
            train_config(
                data_dir,
                tmp_path / "target",
                max_steps=2,
                eval_interval=1,
                muon_lr=0.0,
                adamw_lr=0.0,
                weight_decay=0.0,
            ),
            init_from=str(source / "latest_checkpoint.pth"),
        )

        target = torch.load(
            tmp_path / "target" / "latest_checkpoint.pth", weights_only=True
        )
        assert target["step"] == 2
        assert [entry["step"] for entry in summary["history"]] == [1, 2]
        for key, value in source_weights["model_state_dict"].items():
            assert torch.equal(target["model_state_dict"][key], value), key

    def test_a_run_remembers_the_published_model_it_started_from(
        self, data_dir, tmp_path
    ):
        source = tmp_path / "published.pth"
        state = lm_trainer.GPTLanguageModel(model_config()).state_dict()
        torch.save({"model_state_dict": state, "imported_from": "some/model"}, source)
        output_dir = tmp_path / "run"

        train(
            model_config(),
            train_config(data_dir, output_dir, max_steps=3),
            init_from=str(source),
        )
        train(model_config(), train_config(data_dir, output_dir, max_steps=6))

        for name in ("best_model.pth", "latest_checkpoint.pth"):
            saved = torch.load(output_dir / name, weights_only=True)
            assert saved["imported_from"] == "some/model"

    def test_own_checkpoint_takes_precedence_over_init_from(self, data_dir, tmp_path):
        source = tmp_path / "source"
        train(model_config(), train_config(data_dir, source, max_steps=3))
        output_dir = tmp_path / "run"
        train(model_config(), train_config(data_dir, output_dir, max_steps=3))

        summary = train(
            model_config(),
            train_config(data_dir, output_dir, max_steps=6),
            init_from=str(source / "latest_checkpoint.pth"),
        )

        assert [entry["step"] for entry in summary["history"]] == [3, 6]

    def test_early_stopping(self, data_dir, tmp_path):
        """With zero learning rates nothing improves after the first evaluation."""
        summary = train(
            model_config(),
            train_config(
                data_dir,
                tmp_path / "run",
                max_steps=30,
                eval_interval=2,
                muon_lr=0.0,
                adamw_lr=0.0,
                weight_decay=0.0,
                early_stop_patience=2,
            ),
        )

        assert summary["steps"] == 6

    def test_mixture_of_experts_and_bf16(self, data_dir, tmp_path):
        config = model_config(use_moe=True, num_experts=4, top_k_experts=2, ffn_dim=32)

        summary = train(
            config, train_config(data_dir, tmp_path / "run", precision="bf16")
        )

        assert np.isfinite(summary["best_val_loss"])

    def test_vocabulary_mismatch_is_rejected(self, data_dir, tmp_path):
        with pytest.raises(ValueError, match="vocabulary"):
            train(
                model_config(vocab_size=128), train_config(data_dir, tmp_path / "run")
            )


class TestCheckpointGuards:
    def save_fake(self, path, config: Config, **extra) -> None:
        torch.save({"config": config.to_dict(), **extra}, path)

    def test_best_model_of_other_architecture_is_archived(self, tmp_path):
        self.save_fake(
            tmp_path / "best_model.pth", model_config(n_layer=5), arch_version=2
        )

        archive_incompatible_best_model(tmp_path, model_config())

        assert not (tmp_path / "best_model.pth").exists()
        assert (tmp_path / "best_model_32d_5L_64v_arch2.pth").exists()

    def test_archiving_never_overwrites_an_earlier_archive(self, tmp_path):
        for _ in range(2):
            self.save_fake(
                tmp_path / "best_model.pth", model_config(n_layer=5), arch_version=2
            )
            archive_incompatible_best_model(tmp_path, model_config())

        assert (tmp_path / "best_model_32d_5L_64v_arch2.pth").exists()
        assert (tmp_path / "best_model_32d_5L_64v_arch2_2.pth").exists()

    def test_best_model_of_same_architecture_is_kept(self, tmp_path):
        self.save_fake(tmp_path / "best_model.pth", model_config(), arch_version=2)

        archive_incompatible_best_model(tmp_path, model_config())

        assert (tmp_path / "best_model.pth").exists()

    def test_resume_ignores_other_architectures_and_versions(self, tmp_path):
        path = tmp_path / "latest_checkpoint.pth"

        assert find_resume_checkpoint(tmp_path, model_config()) is None
        self.save_fake(path, model_config(n_layer=5), arch_version=2)
        assert find_resume_checkpoint(tmp_path, model_config()) is None
        self.save_fake(path, model_config())  # unversioned, i.e. architecture v1
        assert find_resume_checkpoint(tmp_path, model_config()) is None
        self.save_fake(path, model_config(), arch_version=2)
        assert find_resume_checkpoint(tmp_path, model_config()) == path

    def test_checkpoints_from_before_biases_and_the_rotary_base_still_resume(
        self, tmp_path
    ):
        """Their config has neither field; none of them had a bias."""
        path = tmp_path / "latest_checkpoint.pth"
        added = ("qkv_bias", "rope_base", "tie_embeddings")
        older = {k: v for k, v in model_config().to_dict().items() if k not in added}
        torch.save({"config": older, "arch_version": 2}, path)

        assert find_resume_checkpoint(tmp_path, model_config()) == path
        assert find_resume_checkpoint(tmp_path, model_config(qkv_bias=True)) is None
        assert find_resume_checkpoint(tmp_path, model_config(rope_base=1e6)) is None
        untied = model_config(tie_embeddings=False)
        assert find_resume_checkpoint(tmp_path, untied) is None

    def test_checkpoints_from_before_qk_norm_was_optional_still_resume(self, tmp_path):
        """Their config has no ``qk_norm``; every one of them was trained with it."""
        path = tmp_path / "latest_checkpoint.pth"
        older = {k: v for k, v in model_config().to_dict().items() if k != "qk_norm"}
        torch.save({"config": older, "arch_version": 2}, path)

        assert find_resume_checkpoint(tmp_path, model_config()) == path
        assert find_resume_checkpoint(tmp_path, model_config(qk_norm=False)) is None
