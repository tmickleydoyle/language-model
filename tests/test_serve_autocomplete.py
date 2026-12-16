"""Tests for the autocomplete test server."""

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from serve_autocomplete import Completer, make_handler, parse_request  # noqa: E402

from src.config import Config  # noqa: E402
from src.model.gpt import ModernGPTLanguageModel  # noqa: E402


class CharTokenizer:
    """One token per character, shifted past the special ids."""

    BOS_TOKEN_ID = 2
    EOS_TOKEN_ID = 3
    OFFSET = 4

    def encode(self, text: str) -> list:
        return [ord(char) + self.OFFSET for char in text]

    def decode(self, token_ids: list, skip_special_tokens: bool = False) -> str:
        return "".join(chr(i - self.OFFSET) for i in token_ids if i >= self.OFFSET)


@pytest.fixture
def completer() -> Completer:
    config = Config(
        vocab_size=140,
        n_embd=32,
        n_head=2,
        n_kv_head=1,
        n_layer=1,
        block_size=16,
        dropout=0.0,
        device="cpu",
    )
    return Completer(ModernGPTLanguageModel(config), CharTokenizer(), {"parameters": 1})


def scripted(completer: Completer, monkeypatch, continuation: list) -> list:
    """Make generate append fixed token ids; returns the prompts it was given."""
    prompts = []

    def generate(idx, max_new_tokens, temperature, top_k):
        prompts.append((idx[0].tolist(), max_new_tokens, temperature, top_k))
        return torch.cat([idx, torch.tensor([continuation[:max_new_tokens]])], dim=1)

    monkeypatch.setattr(completer.model, "generate", generate)
    return prompts


def ids(text: str) -> list:
    return CharTokenizer().encode(text)


class TestCompleter:
    def test_returns_only_the_continuation(self, completer, monkeypatch):
        scripted(completer, monkeypatch, ids(" bar"))

        result = completer.complete("foo", max_new_tokens=4)

        assert result["completion"] == " bar"
        assert result["tokens"] == 4
        assert result["ms"] >= 0

    def test_stops_at_end_of_sequence(self, completer, monkeypatch):
        scripted(
            completer, monkeypatch, ids("ab") + [CharTokenizer.EOS_TOKEN_ID] + ids("zz")
        )

        result = completer.complete("x", max_new_tokens=5)

        assert result["completion"] == "ab"
        assert result["tokens"] == 2

    def test_trailing_spaces_are_not_fed_to_the_model_or_doubled(
        self, completer, monkeypatch
    ):
        prompts = scripted(completer, monkeypatch, ids(" bar"))

        result = completer.complete("foo ", max_new_tokens=4)

        assert prompts[0][0] == [CharTokenizer.BOS_TOKEN_ID] + ids("foo")
        assert result["completion"] == "bar"

    def test_long_prompts_keep_the_newest_tokens_and_fit_the_context(
        self, completer, monkeypatch
    ):
        prompts = scripted(completer, monkeypatch, ids("!"))

        completer.complete("a" * 40 + "tail", max_new_tokens=4)

        prompt = prompts[0][0]
        assert len(prompt) == 16 - 4
        assert prompt[-4:] == ids("tail")

    def test_zero_temperature_is_greedy(self, completer, monkeypatch):
        prompts = scripted(completer, monkeypatch, ids("!"))

        completer.complete("abc", max_new_tokens=1, temperature=0, top_k=40)

        assert prompts[0][2:] == (1.0, 1)

    def test_real_generation_is_deterministic_when_greedy(self, completer):
        first = completer.complete("hello", max_new_tokens=6, temperature=0)
        second = completer.complete("hello", max_new_tokens=6, temperature=0)

        assert first["completion"] == second["completion"]
        assert first["tokens"] <= 6


class TestParseRequest:
    def test_defaults(self):
        assert parse_request({"text": "hi"}) == {
            "text": "hi",
            "max_new_tokens": 12,
            "temperature": 0.2,
            "top_k": 5,
        }

    @pytest.mark.parametrize(
        "payload",
        [
            [],
            {},
            {"text": "   "},
            {"text": 5},
            {"text": "x" * 20_001},
            {"text": "hi", "max_new_tokens": 0},
            {"text": "hi", "max_new_tokens": 65},
            {"text": "hi", "max_new_tokens": 2.5},
            {"text": "hi", "max_new_tokens": True},
            {"text": "hi", "temperature": -0.1},
            {"text": "hi", "temperature": 2.1},
            {"text": "hi", "temperature": "hot"},
            {"text": "hi", "top_k": 0},
            {"text": "hi", "top_k": "5"},
        ],
    )
    def test_invalid_requests_are_rejected(self, payload):
        with pytest.raises(ValueError):
            parse_request(payload)


@pytest.fixture
def base_url(completer, tmp_path):
    ui_file = tmp_path / "ui.html"
    ui_file.write_text("<html>ui</html>")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(completer, ui_file))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def post(url: str, body: bytes):
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


class TestHttp:
    def test_serves_the_page_and_model_info(self, base_url):
        with urllib.request.urlopen(base_url + "/") as response:
            assert response.read() == b"<html>ui</html>"
        with urllib.request.urlopen(base_url + "/info") as response:
            assert json.loads(response.read()) == {"parameters": 1}

    def test_complete_round_trip(self, base_url):
        status, body = post(
            base_url + "/complete",
            json.dumps({"text": "hello", "max_new_tokens": 3}).encode(),
        )

        assert status == 200
        assert set(body) == {"completion", "tokens", "ms"}
        assert body["tokens"] <= 3

    @pytest.mark.parametrize(
        "body", [b"not json", b"{}", b'{"text": "hi", "top_k": 0}']
    )
    def test_bad_requests_get_400_with_a_reason(self, base_url, body):
        status, payload = post(base_url + "/complete", body)

        assert status == 400
        assert payload["error"]

    def test_unknown_paths_get_404(self, base_url):
        assert post(base_url + "/nope", b"{}")[0] == 404
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(base_url + "/nope")
        assert error.value.code == 404
