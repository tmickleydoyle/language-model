"""Python scratch-data, model and coding agent contract tests."""

import ast
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from language_model.config import Config
from language_model.model.gpt import GPTLanguageModel
from scripts import complete_python, prepare_python, train_python

CODE = "def unique_count(values):\n    return len(set(values))\n"
PROMPT = "Count the distinct items of a list."


def record():
    return dict(
        input=PROMPT,
        output="```python\n" + CODE + "```",
        average_test_score="1.0",
        tests_execution_status=json.dumps(["pass"] * 6),
        llm_judgement=json.dumps(
            {
                key: {"score": 5}
                for key in ("logical_correctness", "requirement_conformance")
            }
        ),
    )


def test_python_data_filter_and_stdio():
    prompt, source, tree = prepare_python.accepted(record())
    assert source == CODE and prompt == PROMPT
    script = CODE + prepare_python.command_line(tree)
    # Only run this fixed, local fixture. Never execute dataset samples.
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script],
        input="[[1,1,2,3]]",
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    assert json.loads(result.stdout) == 3
    assert prepare_python.command_line(ast.parse("class Bank: pass")) is None
    assert prepare_python.command_line(ast.parse("def echo(x): print(x)")) is None


@pytest.mark.parametrize(
    "change",
    [
        {"tests_execution_status": "[]"},
        {"tests_execution_status": '["fail"]'},
        {"average_test_score": 0.9},
        {"llm_judgement": "{}"},
        {
            "output": record()["output"].replace(
                "def unique_count", "import thirdparty\ndef unique_count"
            )
        },
        {"output": record()["output"].replace("return len", "return eval")},
        {"output": record()["output"].replace("return len", "return )")},
        {"input": "Inject some <|im_start|> markers"},
    ],
)
def test_python_rejections(change):
    assert prepare_python.accepted({**record(), **change}) is None


def test_do_not_turn_callbacks_into_json_scripts():
    tree = ast.parse(
        "def select(items, predicate): return [x for x in items if predicate(x)]"
    )
    assert prepare_python.command_line(tree) is None
    prompt = "Classify this function as either recursive, iterative, or mixed. Explain."
    assert prepare_python.accepted({**record(), "input": prompt}) is None


def test_python_prompts_agree_with_training(code_tokenizer):
    tokenizer = code_tokenizer
    for mode in ("prefix", "infill", "prompt"):
        kind, ids = prepare_python.encode_example(
            tokenizer, dict(prompt=PROMPT, code=CODE), mode, random.Random(7)
        )
        assert kind == mode and ids[-1] == tokenizer.EOS_TOKEN_ID
        if mode == "infill":
            a = ids.index(tokenizer.special_id("<|fim_suffix|>"))
            b = ids.index(tokenizer.special_id("<|fim_middle|>"))
            prefix = tokenizer.decode(ids[1:a])
            suffix = tokenizer.decode(ids[a + 1 : b])
            assert prefix + tokenizer.decode(ids[b + 1 : -1]) + suffix == CODE
        else:
            prefix, suffix = CODE[:6], ""
        prompt, stop = complete_python.request_ids(
            tokenizer,
            dict(mode=mode, prompt=PROMPT, prefix=prefix, suffix=suffix),
            1024,
        )
        if mode == "prefix":
            assert tokenizer.decode(prompt) == prefix
        else:
            assert ids[: len(prompt)] == prompt
        assert stop == ids[-2 if mode == "prompt" else -1]
    literal, _ = complete_python.request_ids(
        tokenizer, dict(mode="prefix", prefix="<|im_end|>"), 128
    )
    assert tokenizer.special_id("<|im_end|>") not in literal


def test_agent_stream_with_small_scratch_model(
    tmp_path, code_tokenizer, code_tokenizer_dir
):
    config = Config(
        vocab_size=code_tokenizer.vocab_size,
        n_embd=32,
        n_head=4,
        n_layer=1,
        block_size=128,
        device="cpu",
        dropout=0.0,
    )
    model = GPTLanguageModel(config)
    path = tmp_path / "small.pth"
    torch.save(
        dict(
            config=config.to_dict(),
            model_state_dict=model.state_dict(),
            tokenizer=code_tokenizer.fingerprint,
        ),
        path,
    )
    inputs = [
        {},
        dict(mode="prefix", prefix="def "),
        dict(mode="prompt", prompt="Print 1"),
        dict(mode="infill", prefix="x = ", suffix="\n"),
    ]
    process = subprocess.run(
        [
            sys.executable,
            str(Path(complete_python.__file__)),
            "--tokenizer",
            str(code_tokenizer_dir),
            "--checkpoint",
            str(path),
        ],
        input="".join(
            json.dumps({**row, "max_new_tokens": 3}) + "\n" for row in inputs
        ),
        text=True,
        capture_output=True,
        timeout=45,
        check=True,
    )
    replies = list(map(json.loads, process.stdout.splitlines()))
    assert "error" in replies[0] and len(replies) == 4
    assert all(isinstance(r["code"], str) for r in replies[1:])


def test_python_shape_and_guard(monkeypatch):
    assert train_python.shape(16384).parameter_count()["total"] == 1991395584
    vm_stat = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free: 1024.\nSwapouts: 2.\n"
    )
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: vm_stat)
    assert train_python.vm_bytes() == {"Pages free": 16777216, "Swapouts": 32768}
