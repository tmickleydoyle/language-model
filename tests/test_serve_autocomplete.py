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

from serve_autocomplete import (
    Completer,
    RecentLearner,
    SentPrompts,
    _Guide,
    make_handler,
    parse_request,
    split_typed_text,
    suggest,
)

from language_model.config import Config
from language_model.model.gpt import GPTLanguageModel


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
    return Completer(GPTLanguageModel(config), CharTokenizer(), {"parameters": 1})


def scripted(completer: Completer, monkeypatch, continuation: list) -> list:
    """Make generate append fixed token ids; returns the prompts it was given."""
    prompts = []

    def generate(idx, max_new_tokens, temperature, top_k, **steering):
        prompts.append((idx[0].tolist(), max_new_tokens, temperature, top_k))
        return torch.cat([idx, torch.tensor([continuation[:max_new_tokens]])], dim=1)

    monkeypatch.setattr(completer.model, "generate", generate)
    return prompts


def ids(text: str) -> list:
    return CharTokenizer().encode(text)


class TestSplitTypedText:
    @pytest.mark.parametrize(
        "text, context, required",
        [
            ("The capital o", "The capital", " o"),
            ("Write a function that", "Write a function", " that"),
            ("Write a function that ", "Write a function that", " "),
            ("two  spaces  ", "two  spaces", "  "),
            ("Wri", "", "Wri"),
            ("line one\nli", "line one\n", "li"),
            ("ends with newline\n", "ends with newline\n", ""),
        ],
    )
    def test_splits_at_the_last_word_boundary(self, text, context, required):
        assert split_typed_text(text) == (context, required)
        assert context + required == text


class TestCompleter:
    def test_model_reads_up_to_the_word_boundary_and_returns_only_new_text(
        self, completer, monkeypatch
    ):
        prompts = scripted(completer, monkeypatch, ids(" bar baz"))

        result = completer.complete("foo ba", max_new_tokens=5)

        assert prompts[0][0] == [CharTokenizer.BOS_TOKEN_ID] + ids("foo")
        assert prompts[0][1] == 5 + len(" ba")  # room to spell out the typed part
        assert result["completion"] == "r baz"
        assert result["ms"] >= 0

    def test_stops_at_end_of_sequence(self, completer, monkeypatch):
        scripted(
            completer,
            monkeypatch,
            ids(" xab") + [CharTokenizer.EOS_TOKEN_ID] + ids("zz"),
        )

        result = completer.complete("w x", max_new_tokens=5)

        assert result["completion"] == "ab"
        assert result["tokens"] == 4

    def test_trailing_spaces_are_not_fed_to_the_model_or_doubled(
        self, completer, monkeypatch
    ):
        prompts = scripted(completer, monkeypatch, ids(" bar"))

        result = completer.complete("foo ", max_new_tokens=4)

        assert prompts[0][0] == [CharTokenizer.BOS_TOKEN_ID] + ids("foo")
        assert result["completion"] == "bar"

    def test_no_suggestion_when_the_model_does_not_spell_what_was_typed(
        self, completer, monkeypatch
    ):
        scripted(completer, monkeypatch, ids(" qux"))

        assert completer.complete("foo ba", max_new_tokens=4)["completion"] == ""

    def test_long_prompts_keep_the_newest_tokens_and_fit_the_context(
        self, completer, monkeypatch
    ):
        prompts = scripted(completer, monkeypatch, ids(" tail!"))

        completer.complete("a " * 20 + "b c d tail", max_new_tokens=4)

        prompt, new_tokens = prompts[0][0], prompts[0][1]
        assert len(prompt) + new_tokens == 16
        assert prompt[-5:] == ids("b c d")

    def test_a_long_unbroken_run_is_not_a_word_to_finish(self, completer, monkeypatch):
        prompts = scripted(completer, monkeypatch, ids("never used"))

        result = completer.complete("see https://example.com/" + "a" * 80)

        assert result["completion"] == ""
        assert prompts == []

    def test_zero_temperature_is_greedy(self, completer, monkeypatch):
        prompts = scripted(completer, monkeypatch, ids("!"))

        completer.complete("abc", max_new_tokens=1, temperature=0, top_k=40)

        assert prompts[0][2:] == (1.0, 1)

    def test_real_generation_continues_the_half_typed_word(self, completer):
        """With an untrained model only the constraint can make this hold."""
        generated = []
        original = completer.model.generate

        def spy(idx, **kwargs):
            output = original(idx, **kwargs)
            generated.append(CharTokenizer().decode(output[0, idx.shape[1] :].tolist()))
            return output

        completer.model.generate = spy
        for temperature in (0, 1.0):
            result = completer.complete(
                "ab cd", max_new_tokens=3, temperature=temperature
            )
            assert generated[-1].startswith(" cd")
            assert result["completion"] == generated[-1][len(" cd") :]
            assert len(result["completion"]) == 3

    def test_real_generation_is_deterministic_when_greedy(self, completer):
        first = completer.complete("hello", max_new_tokens=6, temperature=0)
        second = completer.complete("hello", max_new_tokens=6, temperature=0)

        assert first["completion"] == second["completion"]
        assert first["tokens"] <= 6 + len("hello")


class TestParseRequest:
    def test_defaults(self):
        assert parse_request({"text": "hi"}) == {
            "text": "hi",
            "max_new_tokens": 12,
            "temperature": 0.2,
            "top_k": 5,
            "min_confidence": 0.0,
            "use_learned": True,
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
            {"text": "hi", "use_learned": "yes"},
            {"text": "hi", "min_confidence": 1.5},
            {"text": "hi", "min_confidence": "high"},
        ],
    )
    def test_invalid_requests_are_rejected(self, payload):
        with pytest.raises(ValueError):
            parse_request(payload)


class TestSentPrompts:
    def test_keeps_prompts_in_order_and_returns_the_recent_ones(self):
        sent = SentPrompts()
        for city in ("Ohio", "Texas", "Maine"):
            assert sent.add(f"The capital of {city}")

        assert len(sent) == 3
        assert sent.recent(2) == ["The capital of Texas", "The capital of Maine"]

    def test_sending_again_makes_a_prompt_most_recent(self):
        sent = SentPrompts()
        for city in ("Ohio", "Texas", "Ohio"):
            sent.add(f"The capital of {city}")

        assert sent.recent(5) == ["The capital of Texas", "The capital of Ohio"]

    def test_too_short_prompts_are_not_kept(self):
        sent = SentPrompts()

        assert not sent.add("  hi  ")
        assert len(sent) == 0

    def test_oldest_entries_are_dropped_at_the_limit(self, monkeypatch):
        monkeypatch.setattr(SentPrompts, "MAX_ENTRIES", 2)
        sent = SentPrompts()
        for city in ("Ohio", "Texas", "Maine"):
            sent.add(f"The capital of {city}")

        assert sent.recent(5) == ["The capital of Texas", "The capital of Maine"]

    def test_persists_and_clears(self, tmp_path):
        path = tmp_path / "nested" / "sent.jsonl"
        SentPrompts(path).add("The capital of Ohio")

        reloaded = SentPrompts(path)
        assert reloaded.recent(1) == ["The capital of Ohio"]
        assert json.loads(path.read_text().strip()) == {"text": "The capital of Ohio"}

        reloaded.clear()
        assert len(SentPrompts(path)) == 0


SENTENCE = "cats nap"


@pytest.fixture
def learner(completer, monkeypatch) -> RecentLearner:
    # The test model is tiny and untrained: give it room to learn one sentence.
    monkeypatch.setattr(RecentLearner, "MAX_STEPS", 300)
    monkeypatch.setattr(RecentLearner, "LEARNING_RATE", 1e-2)
    return RecentLearner(completer)


def same_weights(first: Completer, second: Completer) -> bool:
    return all(
        torch.equal(a, b)
        for a, b in zip(
            first.model.state_dict().values(),
            second.model.state_dict().values(),
            strict=False,
        )
    )


class TestRecentLearner:
    def test_starts_equal_to_the_base_model(self, learner):
        assert learner.adapted.model is not learner.base.model
        assert same_weights(learner.adapted, learner.base)

    def test_learns_a_sent_prompt_and_reuses_it_in_new_wording(self, learner):
        before = {
            key: value.clone() for key, value in learner.base.model.state_dict().items()
        }

        result = learner.learn([SENTENCE])

        assert 0 < result["steps"] < RecentLearner.MAX_STEPS  # stopped once learned
        assert result["prompts"] == 1
        # the half-typed word is finished from what was learned
        assert (
            learner.adapted.complete("cats n", max_new_tokens=2, temperature=0)[
                "completion"
            ]
            == "ap"
        )
        # the trained model itself is untouched
        for key, value in learner.base.model.state_dict().items():
            assert torch.equal(value, before[key]), key

    def test_relearning_restarts_from_the_base_model(self, learner):
        learner.learn([SENTENCE])
        once = {k: v.clone() for k, v in learner.adapted.model.state_dict().items()}

        learner.learn(["dogs run"])
        learner.learn([SENTENCE])

        # same starting point and same data: no trace of the prompt in between
        for key, value in learner.adapted.model.state_dict().items():
            assert torch.allclose(value, once[key], atol=1e-6), key

    def test_reset_and_empty_window_return_to_the_base_model(self, learner):
        learner.learn([SENTENCE])
        assert not same_weights(learner.adapted, learner.base)

        learner.reset()
        assert same_weights(learner.adapted, learner.base)

        learner.learn([SENTENCE])
        assert learner.learn([])["steps"] == 0
        assert same_weights(learner.adapted, learner.base)

    def test_step_cap_bounds_the_update(self, completer, monkeypatch):
        monkeypatch.setattr(RecentLearner, "MAX_STEPS", 2)
        monkeypatch.setattr(RecentLearner, "TARGET_LOSS", 0.0)

        assert RecentLearner(completer).learn([SENTENCE])["steps"] == 2

    def test_long_prompts_are_cut_to_the_context(self, learner):
        assert learner.learn(["word " * 40])["prompts"] == 1


class TestSuggest:
    def test_uses_the_adapted_or_the_base_model(self, learner):
        learner.learn([SENTENCE])
        request = dict(text="cats n", max_new_tokens=2, temperature=0, top_k=1)

        adapted = suggest(learner, use_learned=True, **request)
        base = suggest(learner, use_learned=False, **request)

        assert (adapted["completion"], adapted["source"]) == ("ap", "adapted")
        assert base["source"] == "base"
        assert base["completion"] != "ap"


class TestConfidence:
    """Suggestions stop before the first token the model is unsure about."""

    def guide(self, completer, min_confidence: float, required: str = "") -> _Guide:
        return _Guide(
            completer, prompt_len=1, required=required, min_confidence=min_confidence
        )

    def logits(self, completer, **favoured: float) -> torch.Tensor:
        """Next-token logits that give the named characters these probabilities."""
        vocab_size = completer.model.config.vocab_size
        probabilities = torch.full((1, vocab_size), 1e-9)
        for char, probability in favoured.items():
            probabilities[0, ids(char)[0]] = probability
        return probabilities.log()

    def test_confident_token_is_the_only_one_allowed(self, completer):
        guide = self.guide(completer, 0.5)

        out = guide(torch.tensor([[2]]), self.logits(completer, a=0.9, b=0.1))

        assert out.argmax().item() == ids("a")[0]
        assert torch.isinf(out).sum().item() == out.numel() - 1
        assert guide.confidences == [pytest.approx(0.9, abs=1e-3)]

    def test_unsure_token_ends_the_suggestion(self, completer):
        guide = self.guide(completer, 0.5)

        out = guide(torch.tensor([[2]]), self.logits(completer, a=0.4, b=0.35, c=0.25))

        assert out.argmax().item() == CharTokenizer.EOS_TOKEN_ID
        assert guide.confidences == []
        assert guide.stopped_mid_word  # the rejected token was a letter

    def test_stopping_before_a_space_is_not_mid_word(self, completer):
        guide = self.guide(completer, 0.9)

        guide(torch.tensor([[2]]), self.logits(completer, **{" ": 0.6, "a": 0.4}))

        assert not guide.stopped_mid_word

    def test_without_a_threshold_logits_pass_through(self, completer):
        logits = self.logits(completer, a=0.4, b=0.6)

        assert torch.equal(
            self.guide(completer, 0.0)(torch.tensor([[2]]), logits), logits
        )

    def test_typed_characters_are_spelled_before_confidence_counts(self, completer):
        """'b' is far more likely, but the user typed 'a'."""
        guide = self.guide(completer, 0.5, required="a")

        out = guide(torch.tensor([[2]]), self.logits(completer, a=0.01, b=0.99))

        assert out.argmax().item() == ids("a")[0]

    def test_untrained_model_suggests_nothing_when_confidence_is_required(
        self, completer
    ):
        result = completer.complete(
            "cats n", max_new_tokens=4, temperature=0, min_confidence=0.5
        )

        assert result["completion"] == ""
        assert result["confidence"] is None

    def test_learned_prompt_is_suggested_with_high_confidence(self, learner):
        learner.learn([SENTENCE])

        result = learner.adapted.complete(
            "cats n", max_new_tokens=4, temperature=0, min_confidence=0.5
        )

        assert result["completion"] == "ap"
        assert result["confidence"] >= 0.5

    def test_half_a_word_the_model_is_unsure_about_is_dropped(
        self, completer, monkeypatch
    ):
        """Generation ' de fg' stopped mid-word after 'fg': only ' de' is kept."""

        def generate(idx, logits_processor, **settings):
            logits_processor.stopped_mid_word = True
            return torch.cat([idx, torch.tensor([ids(" c de fg")])], dim=1)

        monkeypatch.setattr(completer.model, "generate", generate)

        result = completer.complete(
            "ab c", max_new_tokens=6, temperature=0, min_confidence=0.5
        )

        assert result["completion"] == " de"


@pytest.fixture
def base_url(learner, tmp_path):
    ui_file = tmp_path / "ui.html"
    ui_file.write_text("<html>ui</html>")
    sent = SentPrompts(tmp_path / "sent.jsonl")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(learner, sent, ui_file))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def post(url: str, body: bytes, **headers: str):
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json", **headers}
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
            assert json.loads(response.read()) == {
                "parameters": 1,
                "sent_prompts": 0,
                "recent_prompts": RecentLearner.RECENT_PROMPTS,
                "sent": [],
            }

    def test_complete_round_trip(self, base_url):
        status, body = post(
            base_url + "/complete",
            json.dumps({"text": "hello", "max_new_tokens": 3}).encode(),
        )

        assert status == 200
        assert set(body) == {"completion", "tokens", "ms", "confidence", "source"}
        assert body["source"] == "adapted"
        assert body["tokens"] <= 3 + len("hello")

    def test_send_teaches_the_model_and_forget_undoes_it(self, base_url):
        def ask(use_learned: bool) -> dict:
            body = {"text": "cats n", "max_new_tokens": 2, "temperature": 0}
            return post(
                base_url + "/complete",
                json.dumps({**body, "use_learned": use_learned}).encode(),
            )[1]

        before = ask(True)["completion"]

        status, body = post(
            base_url + "/remember", json.dumps({"text": SENTENCE}).encode()
        )
        assert status == 200
        assert (body["remembered"], body["sent_prompts"]) == (True, 1)
        assert body["learning"]["prompts"] == 1 and body["learning"]["steps"] > 0

        after = ask(True)
        assert (after["completion"], after["source"]) == ("ap", "adapted")
        assert (ask(False)["completion"], ask(False)["source"]) == (before, "base")

        with urllib.request.urlopen(base_url + "/info") as response:
            assert json.loads(response.read())["sent"] == [SENTENCE]

        assert post(base_url + "/forget", b"{}") == (200, {"sent_prompts": 0})
        assert ask(True)["completion"] == before

    def test_too_short_prompts_are_not_learned(self, base_url):
        status, body = post(base_url + "/remember", json.dumps({"text": "hi"}).encode())

        assert (status, body) == (
            200,
            {"remembered": False, "sent_prompts": 0, "learning": None},
        )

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

    @pytest.mark.parametrize(
        "headers",
        [
            {"Origin": "http://evil.example"},
            {"Host": "evil.example:8765"},
            # A name pointed at this machine, with a matching Origin
            {"Host": "evil.example:8765", "Origin": "http://evil.example:8765"},
            {"Host": ""},
            {"Host": "[::1]evil.example:8765"},
            {"Host": "127.0.0.1.evil.example:8765"},
        ],
    )
    def test_requests_from_other_sites_are_refused(self, base_url, headers):
        assert post(base_url + "/forget", b"{}", **headers)[0] == 403
        assert post(base_url + "/remember", b'{"text": "hello"}', **headers)[0] == 403
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(
                urllib.request.Request(base_url + "/info", headers=headers)
            )
        assert error.value.code == 403

    def test_the_page_itself_may_post(self, base_url):
        assert post(base_url + "/forget", b"{}", Origin=base_url)[0] == 200
        localhost = base_url.replace("127.0.0.1", "localhost")
        host = localhost.removeprefix("http://")
        assert post(base_url + "/forget", b"{}", Host=host, Origin=localhost)[0] == 200

    def test_unknown_paths_get_404(self, base_url):
        assert post(base_url + "/nope", b"{}")[0] == 404
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(base_url + "/nope")
        assert error.value.code == 404
