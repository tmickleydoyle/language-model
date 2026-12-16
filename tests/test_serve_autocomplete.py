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

from serve_autocomplete import (  # noqa: E402
    Completer,
    TypedMemory,
    make_handler,
    parse_request,
    suggest,
)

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
            "use_memory": True,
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
            {"text": "hi", "use_memory": "yes"},
        ],
    )
    def test_invalid_requests_are_rejected(self, payload):
        with pytest.raises(ValueError):
            parse_request(payload)


OHIO = "What is the capital of Ohio?"


class TestTypedMemory:
    def test_suggests_the_rest_of_a_remembered_prompt(self):
        memory = TypedMemory()
        assert memory.suggest("What is the capital of") is None

        assert memory.add(OHIO)

        assert memory.suggest("What is the capital of") == " Ohio?"
        assert memory.suggest("What is the capital of ") == "Ohio?"

    def test_completes_a_half_typed_word(self):
        memory = TypedMemory()
        memory.add(OHIO)

        assert memory.suggest("What is the cap") == "ital of Ohio?"

    def test_matches_ignore_case_and_text_before_the_match(self):
        memory = TypedMemory()
        memory.add(OHIO)

        assert memory.suggest("Tell me, what is the capital of") == " Ohio?"

    def test_matches_start_at_word_boundaries(self):
        """'hat is the capital of' occurs inside the entry but is not a word start."""
        memory = TypedMemory()
        memory.add(OHIO)

        assert (
            memory.suggest("That is the capital of") == " Ohio?"
        )  # "is the capital of"
        assert memory.suggest("xhat is the cap") == "ital of Ohio?"  # "is the cap"
        assert memory.suggest("somewhat is th") is None  # only "is th": too short

    def test_short_or_complete_matches_give_nothing(self):
        memory = TypedMemory()
        memory.add(OHIO)

        assert memory.suggest("What is") is None
        assert memory.suggest(OHIO) is None

    def test_longest_match_wins_then_most_recent(self):
        memory = TypedMemory()
        memory.add("What is the capital of Ohio?")
        memory.add("What is the capital of Texas?")
        memory.add("Please tell me what is the capital of France?")

        assert memory.suggest("What is the capital of") == " France?"
        assert memory.suggest("tell me what is the capital of") == " France?"
        memory.add("What is the capital of Ohio?")  # sending again makes it most recent
        assert memory.suggest("What is the capital of") == " Ohio?"
        assert len(memory) == 3

    def test_too_short_prompts_are_not_remembered(self):
        memory = TypedMemory()

        assert not memory.add("  hi  ")
        assert len(memory) == 0

    def test_long_suggestions_are_capped(self):
        memory = TypedMemory()
        memory.add("Remember this: " + "x" * 500)

        assert len(memory.suggest("Remember this:")) == TypedMemory.MAX_SUGGESTION_CHARS

    def test_oldest_entries_are_dropped_at_the_limit(self, monkeypatch):
        monkeypatch.setattr(TypedMemory, "MAX_ENTRIES", 2)
        memory = TypedMemory()
        for city in ("Ohio", "Texas", "Maine"):
            memory.add(f"The capital question about {city}")

        assert len(memory) == 2
        assert memory.suggest("The capital question about") == " Maine"

    def test_persists_and_clears(self, tmp_path):
        path = tmp_path / "nested" / "memory.jsonl"
        TypedMemory(path).add(OHIO)

        reloaded = TypedMemory(path)
        assert reloaded.suggest("What is the capital of") == " Ohio?"
        assert json.loads(path.read_text().strip()) == {"text": OHIO}

        reloaded.clear()
        assert len(TypedMemory(path)) == 0


class TestSuggest:
    def test_memory_is_consulted_before_the_model(self, completer, monkeypatch):
        prompts = scripted(completer, monkeypatch, ids(" model"))
        memory = TypedMemory()
        memory.add(OHIO)
        request = dict(
            text="What is the capital of", max_new_tokens=6, temperature=0, top_k=1
        )

        hit = suggest(completer, memory, use_memory=True, **request)
        bypassed = suggest(completer, memory, use_memory=False, **request)
        miss = suggest(
            completer, memory, use_memory=True, **{**request, "text": "Unrelated text"}
        )

        assert (hit["completion"], hit["source"], hit["tokens"]) == (
            " Ohio?",
            "memory",
            0,
        )
        assert (bypassed["completion"], bypassed["source"]) == (" model", "model")
        assert miss["source"] == "model"
        assert len(prompts) == 2  # the model only ran when memory did not answer


@pytest.fixture
def base_url(completer, tmp_path):
    ui_file = tmp_path / "ui.html"
    ui_file.write_text("<html>ui</html>")
    memory = TypedMemory(tmp_path / "memory.jsonl")
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), make_handler(completer, memory, ui_file)
    )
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
            assert json.loads(response.read()) == {"parameters": 1, "memory_entries": 0}

    def test_complete_round_trip(self, base_url):
        status, body = post(
            base_url + "/complete",
            json.dumps({"text": "hello", "max_new_tokens": 3}).encode(),
        )

        assert status == 200
        assert set(body) == {"completion", "tokens", "ms", "source"}
        assert body["source"] == "model"
        assert body["tokens"] <= 3

    def test_remember_then_complete_then_forget(self, base_url):
        ask = json.dumps(
            {"text": "What is the capital of", "max_new_tokens": 3}
        ).encode()

        status, body = post(base_url + "/remember", json.dumps({"text": OHIO}).encode())
        assert (status, body) == (200, {"remembered": True, "memory_entries": 1})

        status, body = post(base_url + "/complete", ask)
        assert (body["completion"], body["source"]) == (" Ohio?", "memory")

        status, body = post(base_url + "/forget", b"{}")
        assert (status, body) == (200, {"memory_entries": 0})
        assert post(base_url + "/complete", ask)[1]["source"] == "model"

    @pytest.mark.parametrize("body", [b"not json", b"{}", b'{"text": 7}'])
    def test_bad_remember_requests_get_400(self, base_url, body):
        status, payload = post(base_url + "/remember", body)

        assert status == 400
        assert payload["error"]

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
