"""Tests for the scripts that prepare data for, evaluate and export a code model."""

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import download_code_data
import eval_code
import export_llama
import pretokenize_code

from language_model.config import Config
from language_model.data.code_samples import (
    apply_edit_blocks,
    edit_prompt,
    parse_edit_blocks,
)
from language_model.data.token_dataset import TokenDataset
from language_model.model.gpt import GPTLanguageModel
from language_model.tokenizer_hf import HFTokenizer

OLD = """export function load(id: string) {
  const url = '/items/' + id
  return api.get(url)
}

export const limit = 20
"""
NEW = OLD.replace("id: string", "id: number").replace("limit = 20", "limit = 50")
RECORDS = [
    {"repo": "me/app", "path": "src/a.ts", "text": OLD},
    {
        "repo": "me/app",
        "path": "src/b.ts",
        "text": NEW,
        "old": OLD,
        "message": "Use numeric ids",
    },
    {"repo": "you/lib", "path": "index.ts", "text": NEW},
]


def write_jsonl(path: Path, records: list) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records))


@pytest.fixture
def llama(code_tokenizer) -> GPTLanguageModel:
    """A small model without QK-norm, which is to say a small Llama."""
    config = Config(
        vocab_size=code_tokenizer.vocab_size,
        n_embd=32,
        n_head=4,
        n_kv_head=2,
        n_layer=2,
        block_size=1024,
        dropout=0.0,
        qk_norm=False,
        device="cpu",
    )
    model = GPTLanguageModel(config).eval()
    for parameter in model.parameters():
        if parameter.ndim == 2:
            torch.nn.init.normal_(parameter, std=0.2)
    return model


@pytest.fixture
def checkpoint(llama, code_tokenizer, tmp_path) -> Path:
    path = tmp_path / "run" / "best_model.pth"
    path.parent.mkdir()
    torch.save(
        {
            "model_state_dict": llama.state_dict(),
            "config": llama.config.to_dict(),
            "vocab_size": llama.config.vocab_size,
            "tokenizer": code_tokenizer.fingerprint,
        },
        path,
    )
    return path


class TestCorpus:
    def source(self, name: str) -> str:
        return f"export const {name} = 1\n" * 4

    def test_local_repositories_are_read_one_at_a_time(self, tmp_path):
        files = {
            "app/src/b.ts": self.source("b"),
            "app/src/a.tsx": self.source("a"),
            "app/package.json": '{"name": "app", "private": true, "version": "0.0.1"}\n',
            "app/node_modules/dep/index.ts": self.source("dep"),
            "app/.next/cache.ts": self.source("cache"),
            "app/package-lock.json": '{"lockfileVersion": 3, "packages": {"": {"name": "app"}}}\n',
            "app/logo.png": "not source",
            "lib/index.ts": self.source("lib"),
        }
        for name, text in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

        records = list(
            download_code_data.local_records(tmp_path, (".ts", ".tsx", ".json"))
        )

        assert [(record["repo"], record["path"]) for record in records] == [
            ("app", "package.json"),
            ("app", "src/a.tsx"),
            ("app", "src/b.ts"),
            ("lib", "index.ts"),
        ]
        assert records[1]["text"] == self.source("a")

    def test_a_directory_that_is_a_repository_is_read_as_one(self, tmp_path):
        repository = tmp_path / "app"
        (repository / "src").mkdir(parents=True)
        (repository / "package.json").write_text("{}")
        (repository / "src" / "a.ts").write_text(self.source("a"))

        records = list(download_code_data.local_records(repository, (".ts",)))

        assert [(record["repo"], record["path"]) for record in records] == [
            ("app", "src/a.ts")
        ]

    def test_minified_tiny_and_huge_text_is_not_source(self):
        assert download_code_data.is_source(self.source("a"))
        assert not download_code_data.is_source("let a = 1\n")
        assert not download_code_data.is_source(
            "a" * (download_code_data.MAX_CHARS + 1)
        )
        assert not download_code_data.is_source(
            "var a=1;" * download_code_data.MAX_LINE_CHARS
        )

    def test_copies_are_dropped_and_later_versions_of_a_file_marked(self):
        first = {"repo": "me/app", "path": "a.ts", "text": self.source("a")}
        later = {**first, "text": self.source("b"), "old": self.source("a")}
        other = {"repo": "me/app", "path": "b.ts", "text": self.source("c")}
        tiny = {"repo": "me/app", "path": "c.ts", "text": "x"}

        kept = list(download_code_data.clean([first, dict(first), later, other, tiny]))

        assert [record["text"] for record in kept] == [
            self.source("a"),
            self.source("b"),
            self.source("c"),
        ]
        assert [record.get("repeat", False) for record in kept] == [False, True, False]

    def test_a_repository_always_lands_in_the_same_split(self):
        splits = [download_code_data.split_of(f"owner/repo{n}") for n in range(400)]

        assert splits == [
            download_code_data.split_of(f"owner/repo{n}") for n in range(400)
        ]
        assert 10 < splits.count("val") < 80


class FakePool:
    """Runs the pool's work in this process."""

    def __init__(self, processes, initializer, initargs):
        initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        pass

    def imap(self, function, iterable, chunksize):
        return map(function, iterable)


class TestPretokenize:
    SETTINGS = {
        "max_tokens": 1024,
        "infill_rate": 0.5,
        "edit_rate": 1.0,
        "stride": 64,
        "seed": 1,
    }

    def test_consecutive_records_of_a_repository_form_a_group(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(pretokenize_code, "MAX_FILES_PER_SAMPLE", 2)
        path = tmp_path / "train.jsonl"
        repos = ["a", "a", "a", "b", "a"]
        write_jsonl(
            path, [{"repo": repo, "text": str(n)} for n, repo in enumerate(repos)]
        )

        groups = list(pretokenize_code.repository_groups(path))

        assert [number for number, _ in groups] == [0, 1, 2, 3]
        assert [[record["text"] for record in records] for _, records in groups] == [
            ["0", "1"],
            ["2"],
            ["3"],
            ["4"],
        ]

    def test_samples_do_not_depend_on_the_worker(self, code_tokenizer_dir):
        pretokenize_code.init_worker(str(code_tokenizer_dir), self.SETTINGS)

        first = pretokenize_code.build_samples((3, RECORDS[:2]))
        again = pretokenize_code.build_samples((3, RECORDS[:2]))
        other = pretokenize_code.build_samples((4, RECORDS[:2]))

        assert first == again
        assert "edit" in [kind for kind, _ in first]
        assert first != other

    def test_a_window_starts_at_a_sample_or_inside_a_repositorys_files(
        self, code_tokenizer_dir, code_tokenizer, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(pretokenize_code, "Pool", FakePool)
        write_jsonl(tmp_path / "train.jsonl", RECORDS * 6)
        settings = {**self.SETTINGS, "infill_rate": 0.0}

        tokens, starts = pretokenize_code.process_file(
            tmp_path / "train.jsonl",
            tmp_path,
            "train",
            code_tokenizer_dir,
            code_tokenizer.vocab_size,
            settings,
        )

        written = np.fromfile(tmp_path / "train.bin", dtype=np.uint16)
        index = np.fromfile(tmp_path / "train.idx", dtype=np.uint64)
        assert (len(written), len(index)) == (tokens, starts)
        firsts = {int(written[start]) for start in index}
        sample_starts = {
            code_tokenizer.special_id("<|repo_name|>"),
            code_tokenizer.special_id("<|im_start|>"),
        }
        assert sample_starts <= firsts
        # Starts inside a repository's files are a stride apart
        inside = [int(s) for s in index if int(written[s]) not in sample_starts]
        assert inside and all(
            (start - before) % 64 == 0
            for start, before in zip(inside, [int(s) for s in index], strict=False)
            if start > before and start - before <= 64
        )

    def test_training_reads_what_was_written(
        self, code_tokenizer_dir, code_tokenizer, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(pretokenize_code, "Pool", FakePool)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "pretokenize_code.py",
                "--data-dir",
                str(tmp_path),
                "--output-dir",
                str(tmp_path / "tokens"),
                "--tokenizer",
                str(code_tokenizer_dir),
                "--max-tokens",
                "1024",
            ],
        )
        write_jsonl(tmp_path / "train.jsonl", RECORDS * 8)
        write_jsonl(tmp_path / "val.jsonl", RECORDS * 4)

        pretokenize_code.main()

        dataset = TokenDataset(tmp_path / "tokens", "train", 64)
        x, y = dataset.get_batch(4, "cpu")
        assert dataset.tokenizer_fingerprint == code_tokenizer.fingerprint
        assert dataset.starts is not None and len(dataset) == len(dataset.starts)
        assert torch.equal(x[:, 1:], y[:, :-1])


class TestEvalCode:
    def test_every_kind_is_scored_on_the_part_the_model_writes(
        self, llama, code_tokenizer
    ):
        results = eval_code.evaluate_code(llama, code_tokenizer, RECORDS)

        assert set(results) == {"files", "infill", "edit"}
        assert results["files"]["cases"] == 3 and results["edit"]["cases"] == 1
        for result in results.values():
            assert result["tokens"] > 0 and np.isfinite(result["loss"])
        assert "exact" not in results["files"]
        assert 0.0 <= results["infill"]["exact"] <= 1.0

    def test_infill_asks_for_the_rest_of_one_line(self, code_tokenizer):
        tok = code_tokenizer
        cases = list(eval_code.infill_cases(tok, RECORDS, 1024, random.Random(0)))

        assert len(cases) == 3
        for prompt, answer, _ in cases:
            assert prompt[-1] == tok.special_id("<|fim_middle|>")
            assert answer[-1] == tok.EOS_TOKEN_ID
            assert "\n" not in tok.decode(answer[:-1])

    def test_an_edit_that_does_not_fit_the_context_is_left_out(self, code_tokenizer):
        assert len(list(eval_code.edit_cases(code_tokenizer, RECORDS, 2048))) == 1
        assert list(eval_code.edit_cases(code_tokenizer, RECORDS, 64)) == []

    def test_the_right_output_counts_as_exact(self, llama, code_tokenizer, monkeypatch):
        """With a model that writes the expected tokens, every case is right."""
        cases = list(eval_code.edit_cases(code_tokenizer, RECORDS, 2048))
        cases += list(
            eval_code.infill_cases(code_tokenizer, RECORDS, 1024, random.Random(0))
        )
        answers = {tuple(prompt): answer for prompt, answer, _ in cases}

        def oracle(idx, max_new_tokens, **kwargs):
            answer = answers[tuple(idx[0].tolist())]
            return torch.cat([idx, torch.tensor([answer])], dim=1)

        monkeypatch.setattr(llama, "generate", oracle)

        assert eval_code.score(llama, code_tokenizer, cases, True)["exact"] == 1.0

    def test_a_completion_is_shown_as_far_as_the_model_is_sure(self):
        tokens, probabilities = [5, 6, 7, 8], [0.9, 0.6, 0.4, 0.99]

        assert eval_code.confident_part(tokens, probabilities, 0.5) == [5, 6]
        assert eval_code.confident_part(tokens, probabilities, 0.0) == tokens
        assert eval_code.confident_part(tokens, probabilities, 0.95) == []

    def test_what_is_shown_is_right_if_the_expected_text_starts_with_it(
        self, llama, code_tokenizer, monkeypatch
    ):
        """A sure start that is right counts, however the rest would have gone."""
        tok = code_tokenizer
        (prompt, answer, _), *_ = eval_code.infill_cases(
            tok, RECORDS, 1024, random.Random(0)
        )
        wrong = tok.encode_literal("zzz")

        def written(outcome):
            monkeypatch.setattr(eval_code, "write", lambda *args: outcome)
            return eval_code.score(llama, tok, [(prompt, answer, None)], True)

        sure_start = written((answer[:2] + wrong, [0.9, 0.9] + [0.1] * len(wrong)))
        sure_and_wrong = written((wrong, [0.9] * len(wrong)))
        unsure = written((answer[:-1], [0.1] * (len(answer) - 1)))

        assert (sure_start["shown"], sure_start["shown_right"]) == (1.0, 1.0)
        assert sure_start["exact"] == 0.0
        assert (sure_and_wrong["shown"], sure_and_wrong["shown_right"]) == (1.0, 0.0)
        assert (unsure["shown"], unsure["exact"]) == (0.0, 1.0)

    def test_calibration_error_is_the_gap_between_confidence_and_accuracy(
        self, llama, code_tokenizer
    ):
        cases = list(eval_code.file_cases(code_tokenizer, RECORDS, 1024))

        result = eval_code.score(llama, code_tokenizer, cases, False)

        assert 0.0 <= result["next_token_right"] <= 1.0
        assert 0.0 <= result["calibration_error"] <= 1.0

    def test_the_model_reports_how_sure_it_is_of_each_token(
        self, llama, code_tokenizer
    ):
        prompt = code_tokenizer.encode_literal("export const a = ")

        tokens, probabilities = eval_code.write(
            llama, prompt, 6, code_tokenizer.EOS_TOKEN_ID
        )

        assert len(tokens) == len(probabilities) <= 6
        assert all(0.0 < probability <= 1.0 for probability in probabilities)

    def test_blocks_the_model_writes_are_applied_to_the_old_file(self, code_tokenizer):
        (_, answer, change), *_ = eval_code.edit_cases(code_tokenizer, RECORDS, 2048)

        blocks = parse_edit_blocks(code_tokenizer.decode(answer[:-1]))

        assert apply_edit_blocks(change[0], blocks) == change[1] == NEW


class TestExportLlama:
    def test_transformers_computes_the_same_logits(
        self, llama, checkpoint, code_tokenizer_dir, tmp_path
    ):
        """The exported directory is a LlamaForCausalLM, to the last digit."""
        transformers = pytest.importorskip("transformers")
        pytest.importorskip("safetensors")

        output = export_llama.export(checkpoint, code_tokenizer_dir, tmp_path / "out")

        exported = transformers.LlamaForCausalLM.from_pretrained(output).eval()
        tokens = torch.randint(0, llama.config.vocab_size, (2, 48))
        with torch.no_grad():
            ours, theirs = llama(tokens)[0], exported(tokens).logits
        assert torch.allclose(ours, theirs, atol=1e-5)

    def test_transformers_uses_it_like_any_other_model(
        self, llama, checkpoint, code_tokenizer, code_tokenizer_dir, tmp_path
    ):
        """The tokenizer, the chat template and generation work from the directory."""
        transformers = pytest.importorskip("transformers")
        pytest.importorskip("safetensors")
        output = export_llama.export(checkpoint, code_tokenizer_dir, tmp_path / "out")

        tokenizer = transformers.AutoTokenizer.from_pretrained(output)
        model = transformers.AutoModelForCausalLM.from_pretrained(output)

        text = "export const limit = 20\n"
        assert tokenizer(text).input_ids == code_tokenizer.encode(text)
        request = f"Raise the limit\n<|file_sep|>src/config.ts\n{text}"
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": request}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt = edit_prompt(code_tokenizer, "Raise the limit", "src/config.ts", text)
        assert tokenizer(chat).input_ids == prompt
        # As the model card does it: the tokenizer's output straight into generate
        inputs = tokenizer(chat, return_tensors="pt")
        ours = llama.generate(torch.tensor([prompt]), max_new_tokens=8, top_k=1)
        theirs = model.generate(
            **inputs, max_new_tokens=8, do_sample=False, eos_token_id=None
        )
        assert torch.equal(ours, theirs)
        assert model.generation_config.eos_token_id == [
            code_tokenizer.EOS_TOKEN_ID,
            code_tokenizer.special_id("<|im_end|>"),
        ]

    def test_the_model_card_says_how_to_use_the_model(
        self, llama, checkpoint, code_tokenizer_dir, tmp_path
    ):
        pytest.importorskip("safetensors")
        output = export_llama.export(checkpoint, code_tokenizer_dir, tmp_path / "out")

        card = (output / "README.md").read_text()

        assert card.startswith("---\nlibrary_name: transformers\n")
        assert f"{sum(p.numel() for p in llama.parameters()):,} parameters" in card
        for prompt in ("<|fim_prefix|>", "apply_chat_template", "<|repo_name|>"):
            assert prompt in card

    def test_a_text_model_starts_with_bos_in_transformers(
        self, tokenizer_dir, tmp_path
    ):
        """Text models are trained on <bos> first; a code model's samples are not."""
        transformers = pytest.importorskip("transformers")
        pytest.importorskip("safetensors")
        plain = HFTokenizer(tokenizer_dir)
        config = Config(
            vocab_size=plain.vocab_size,
            n_embd=32,
            n_head=2,
            n_layer=1,
            block_size=64,
            qk_norm=False,
            device="cpu",
        )
        path = tmp_path / "run" / "best_model.pth"
        path.parent.mkdir()
        torch.save(
            {
                "model_state_dict": GPTLanguageModel(config).state_dict(),
                "config": config.to_dict(),
                "tokenizer": plain.fingerprint,
            },
            path,
        )

        output = export_llama.export(path, tokenizer_dir, tmp_path / "out")

        tokenizer = transformers.AutoTokenizer.from_pretrained(output)
        assert tokenizer("the cat").input_ids == [
            plain.BOS_TOKEN_ID,
            *plain.encode("the cat"),
        ]
        assert "<|fim_prefix|>" not in (output / "README.md").read_text()

    def test_every_weight_is_exported(self, llama):
        tensors = export_llama.llama_tensors(llama.state_dict(), llama.config.n_layer)

        exported = {tensor.data_ptr() for tensor in tensors.values()}
        assert all(parameter.data_ptr() in exported for parameter in llama.parameters())
        assert len(tensors) == sum(1 for _ in llama.parameters())

    def test_a_model_with_qk_norm_is_refused(
        self, checkpoint, code_tokenizer_dir, tmp_path
    ):
        saved = torch.load(checkpoint, weights_only=True)
        saved["config"]["qk_norm"] = True
        torch.save(saved, checkpoint)

        with pytest.raises(ValueError, match="--no-qk-norm"):
            export_llama.export(checkpoint, code_tokenizer_dir, tmp_path / "out")

    def test_a_code_model_gets_no_bos_and_a_chat_template(
        self, llama, code_tokenizer, tokenizer_dir
    ):
        code = export_llama.tokenizer_config(llama.config, code_tokenizer)
        plain = export_llama.tokenizer_config(llama.config, HFTokenizer(tokenizer_dir))

        assert (
            code["add_bos_token"] is False and "<|im_start|>" in code["chat_template"]
        )
        assert plain["add_bos_token"] is True and "chat_template" not in plain

    def test_rotary_pairs_become_neighbours(self):
        """Two heads of four features: (0, 2) and (1, 3) are the rotated pairs."""
        weight = torch.arange(8.0).reshape(8, 1)

        reordered = export_llama.interleave_rotary_pairs(weight, n_head=2)

        assert reordered.flatten().tolist() == [0, 2, 1, 3, 4, 6, 5, 7]

    def test_gguf_holds_the_model_and_its_tokenizer(
        self, llama, checkpoint, code_tokenizer, code_tokenizer_dir, tmp_path
    ):
        gguf = pytest.importorskip("gguf")
        pytest.importorskip("safetensors")

        output = export_llama.export(
            checkpoint, code_tokenizer_dir, tmp_path / "out", gguf=True
        )

        reader = gguf.GGUFReader(output / "model.gguf")
        fields = reader.fields

        def value(key):
            return fields[key].parts[fields[key].data[0]]

        config = llama.config
        assert bytes(value("general.architecture")).decode() == "llama"
        assert int(value("llama.block_count")[0]) == config.n_layer
        assert int(value("llama.attention.head_count_kv")[0]) == config.n_kv_head
        assert int(value("llama.context_length")[0]) == config.block_size
        assert not bool(value("tokenizer.ggml.add_bos_token")[0])
        assert len(fields["tokenizer.ggml.tokens"].data) == config.vocab_size
        tensors = {tensor.name: tensor for tensor in reader.tensors}
        assert len(tensors) == sum(1 for _ in llama.parameters())
        assert "output.weight" not in tensors
        query = torch.from_numpy(np.array(tensors["blk.0.attn_q.weight"].data))
        expected = export_llama.interleave_rotary_pairs(
            llama.blocks[0].attention.q_proj.weight.detach(), config.n_head
        )
        assert torch.equal(query.reshape(expected.shape), expected)
