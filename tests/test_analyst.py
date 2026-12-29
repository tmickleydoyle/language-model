"""Production checks for the analyst data phase and in-training sampling."""

import ast
import json
import random
import sys
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch

from language_model.config import Config
from language_model.data.token_dataset import TokenDataset
from language_model.model.gpt import IGNORE_INDEX, GPTLanguageModel
from scripts import (
    complete_python,
    export_llama,
    prepare_analyst,
    prepare_python,
    train_python,
)


def test_workflows_are_held_out_and_stdlib_is_the_default():
    programs = set()
    prompts = set()
    train_shapes = set()
    for domains, validation in [
        (prepare_analyst.TRAIN, False),
        (prepare_analyst.VALID, True),
    ]:
        topics = Counter()
        families = set()
        standard = 0
        for table in prepare_analyst.tables(domains, validation):
            for example in table.recipes(next(table.inputs())[1]):
                if (example.family in prepare_analyst.HELD_OUT) != validation:
                    continue
                tree = ast.parse(example.code)
                program = prepare_python.fingerprint(ast.dump(tree))
                assert program not in programs and example.prompt not in prompts
                programs.add(program)
                prompts.add(example.prompt)
                families.add(example.family)
                shape = prepare_analyst.program_shape(example.code)
                if validation:
                    assert shape not in train_shapes
                else:
                    train_shapes.add(shape)
                topics[example.topic] += 1
                imports = {
                    a.name
                    for n in ast.walk(tree)
                    if isinstance(n, ast.Import)
                    for a in n.names
                }
                imports.update(
                    n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                )
                if all(
                    name.split(".")[0] in sys.stdlib_module_names for name in imports
                ):
                    standard += 1
                else:
                    assert any(
                        lib in example.prompt
                        for lib in ("pandas", "numpy", "scikit-learn", "Matplotlib")
                    )
        assert standard > sum(topics.values()) / 2
        if validation:
            assert families == prepare_analyst.HELD_OUT
        else:
            assert {
                "records",
                "series",
                "stdlib",
                "group",
                "calendar",
                "plot",
                "clean",
                "report",
                "rolling",
                "numpy",
                "pandas",
                "sklearn",
            } <= topics.keys()


@pytest.mark.parametrize("script", [True, False])
def test_verified_analytics_and_train_only_scaling(script):
    pytest.importorskip("sklearn")
    pytest.importorskip("pandas")
    for recipe in [
        prepare_analyst.Analytics("invoices", "vendor", "tax", "cost", script),
        prepare_analyst.Records("invoices", "vendor", "tax", script),
        prepare_analyst.Records("invoices", "vendor", "tax", script, True),
    ]:
        assert list(prepare_analyst.checked_examples(recipe))
    recipe = prepare_analyst.Learning("invoices", "tax", "cost", script)
    scale = next(
        e for e in prepare_analyst.checked_examples(recipe) if e.family == "zscore"
    )
    leaking = replace(scale, code=scale.code.replace(".fit(train)", ".fit(test)"))
    with pytest.raises(ValueError, match="expected"):
        prepare_analyst.verify(leaking, "")


def test_actual_scripts_and_png(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib").use("Agg")
    monkeypatch.chdir(tmp_path)
    for table in [
        prepare_analyst.Table("invoices", "account", "tax", "CSV", None),
        prepare_analyst.Table(
            "ad spend", "source", "cost", "a JSON array of records", 5
        ),
        prepare_analyst.Series("ad spend", "cost", 4),
        prepare_analyst.Calendar("ad spend", "cost"),
    ]:
        assert list(prepare_analyst.checked_examples(table))
    assert not (tmp_path / "report.png").exists()


def test_wrong_answers_are_rejected():
    assert not prepare_analyst.equal(True, 1)
    bad = prepare_analyst.Example("group", "Totals", "print(2)", 3)
    with pytest.raises(ValueError, match="expected 3"):
        prepare_analyst.verify(bad, "")
    reversed_order = prepare_analyst.Example(
        "report",
        "Ordering",
        """print('{"a": 1, "b": 2}')""",
        {"b": 2, "a": 1},
        "ranked",
    )
    with pytest.raises(ValueError, match="Ordering"):
        prepare_analyst.verify(reversed_order, "")


def test_analyst_modes_and_cursor_preserve_code(code_tokenizer):
    tokenizer = code_tokenizer
    comment = "# Read our CSV.\n"
    program = 'import csv\nimport sys\nfor row in csv.DictReader(sys.stdin):\n    print(row["cost"])\n'
    rec = dict(code=comment + program, first=len(comment), prompt="Read our CSV.")
    for i in range(12):
        context, answer = prepare_analyst.completion(
            tokenizer, dict(rec, mode="infill"), random.Random(i)
        )
        ids = context + answer
        assert tokenizer.decode(answer[:-1]) == "csv.DictReader(sys.stdin)"
        a = ids.index(tokenizer.special_id("<|fim_suffix|>"))
        b = ids.index(tokenizer.special_id("<|fim_middle|>"))
        before = tokenizer.decode(ids[1:a])
        middle = tokenizer.decode(ids[b + 1 : -1])
        after = tokenizer.decode(ids[a + 1 : b])
        assert (
            before.startswith(comment) and before + middle + after == comment + program
        )


def test_mask_only_hides_context_not_input_tokens(code_tokenizer, tmp_path):
    tok = code_tokenizer
    source = "import statistics\nprint(statistics.median([2,5,7]))\n"
    prompt = "Find the median"
    header = f"# {prompt}\n"
    rows = []
    for mode in ["prefix", "infill", "prompt"]:
        record = dict(
            id=mode,
            prompt=prompt,
            code=source if mode == "prompt" else header + source,
            first=len(header),
            mode=mode,
        )
        rows.append(json.dumps(record))
        context, answer = prepare_analyst.completion(tok, record, random.Random(3))
        assert answer[-1] == tok.EOS_TOKEN_ID
        if mode == "prompt":
            assert context == prepare_python.instruction_ids(tok, prompt)
            assert tok.decode(answer[:-2]) == source
        if mode == "prefix":
            assert tok.decode(context) == header and tok.decode(answer[:-1]) == source
    for split in ["train", "validation"]:
        (tmp_path / f"{split}.jsonl").write_text("\n".join(rows))
    prepare_python.encode(tmp_path, tok, completion=prepare_analyst.completion)
    root = tmp_path / "tokens"
    mask_file = root / "train.mask"
    mask = np.fromfile(mask_file, dtype=np.uint8)
    dataset = TokenDataset(root, "train", len(mask) - 1)
    x, y = dataset.get_batch(1, torch.device("cpu"))
    assert x.tolist()[0] == dataset.tokens[:-1].tolist()
    assert y.tolist()[0] == [
        int(token) if selected else IGNORE_INDEX
        for token, selected in zip(dataset.tokens[1:], mask[1:], strict=True)
    ]
    assert 0 < (y == IGNORE_INDEX).sum() < y.numel()
    del dataset
    mask_file.write_bytes(bytes([1, 0]))
    with pytest.raises(ValueError, match="mask"):
        TokenDataset(root, "train", 8)


def test_in_process_answers_match_individual_inference(code_tokenizer, tmp_path):
    tokenizer = code_tokenizer
    cfg = Config(
        n_embd=32,
        n_head=4,
        n_layer=2,
        n_kv_head=2,
        block_size=160,
        dropout=0,
        device="cpu",
        vocab_size=tokenizer.vocab_size,
    )
    model = GPTLanguageModel(cfg)
    requests = [
        dict(mode="prefix", prefix="df.", max_new_tokens=2),
        dict(mode="prompt", prompt="Find the most frequent issue.", max_new_tokens=11),
        dict(mode="infill", prefix="total = ", suffix="(numbers)", max_new_tokens=5),
    ]
    path = tmp_path / "questions.json"
    path.write_text(
        json.dumps([dict(name=str(i), request=q) for i, q in enumerate(requests)])
    )
    probe = train_python.checkpoint_questions(path, tmp_path, cfg, tokenizer)
    state = torch.get_rng_state()
    probe(model, 64, {})
    assert model.training and torch.equal(state, torch.get_rng_state())
    answers = json.loads((tmp_path / "answers-64.json").read_text())["answers"]
    assert [row["code"] for row in answers] == [
        complete_python.complete(model, tokenizer, r) for r in requests
    ]
    path.write_text("[]")
    with pytest.raises(ValueError, match="nonempty"):
        train_python.checkpoint_questions(path, tmp_path, cfg, tokenizer)


def test_python_card_uses_agent_formats(code_tokenizer):
    config = train_python.shape(code_tokenizer.vocab_size)
    checkpoint = dict(train_config={"prompt_format": "single-file-python"})
    card = export_llama.model_card("analyst", config, code_tokenizer, checkpoint)
    assert "apply_chat_template" in card and "<|fim_middle|>" in card
    assert (
        "import json" in card
        and "src/cart.ts" not in card
        and "search/replace" not in card
    )


def test_cancelled_output_prevents_queued_run(tmp_path, monkeypatch):
    (tmp_path / "CANCELLED").touch()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_python.py",
            "--tokenizer",
            "tok",
            "--data-dir",
            "data",
            "--output-dir",
            str(tmp_path),
        ],
    )
    with pytest.raises(SystemExit) as err:
        train_python.main()
    assert err.value.code == 2


def test_reject_resume_with_new_initialization(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_python.py",
            "--tokenizer",
            "tok",
            "--data-dir",
            "data",
            "--output-dir",
            "out",
            "--resume",
            "--init-from",
            "other.pth",
        ],
    )
    with pytest.raises(SystemExit) as error:
        train_python.main()
    assert error.value.code == 2


def test_new_phase_retains_source_and_resets_steps(
    tmp_path, monkeypatch, code_tokenizer_dir
):
    tokens = tmp_path / "inputs"
    tokenizer = train_python.HFTokenizer(str(code_tokenizer_dir))
    tokens.mkdir()
    for split in ("train", "val"):
        with prepare_python.TokenFileWriter(
            tokens / (split + ".bin"), tokenizer.vocab_size
        ) as writer:
            writer.write([1, 2, 3, 4] * 600)
    prepare_python.write_meta(
        tokens, tokenizer.vocab_size, dict(train=2400, val=2400), tokenizer.fingerprint
    )
    source = tmp_path / "general.pth"
    source.write_bytes(b"preserved")
    calls = []
    monkeypatch.setattr(
        train_python, "train", lambda *args, **kwargs: calls.append(kwargs)
    )
    monkeypatch.setattr(
        train_python.shutil,
        "disk_usage",
        lambda p: type("Disk", (), {"free": 80 * 1024**3})(),
    )
    monkeypatch.setattr(
        train_python,
        "vm_bytes",
        lambda: {"Pages free": 32 * 1024**3, "File-backed pages": 0, "Swapouts": 0},
    )
    monkeypatch.setattr(train_python.threading.Thread, "start", lambda self: None)
    monkeypatch.setattr(train_python.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_python.py",
            "--tokenizer",
            str(code_tokenizer_dir),
            "--data-dir",
            str(tokens),
            "--output-dir",
            str(tmp_path / "analyst"),
            "--init-from",
            str(source),
        ],
    )
    train_python.main()
    assert (
        calls == [dict(init_from=str(source), resume=None, on_eval=None)]
        and source.read_bytes() == b"preserved"
    )
