#!/usr/bin/env python3
"""Serve an autocomplete model to a local browser UI.

Loads a checkpoint trained by train_autocomplete.py and answers completion
requests from ui/autocomplete.html. Standard library only; binds to localhost.

Prompts sent from the UI are learned straight away: a working copy of the
model is fine-tuned on the most recent ones (see RecentLearner), so patterns
you just typed show up in later suggestions, also in different wording.

Usage:
  python scripts/serve_autocomplete.py
  python scripts/serve_autocomplete.py --checkpoint autocomplete_model_small/best_model.pth \
      --tokenizer models/tokenizer_small
  # then open http://127.0.0.1:8765
"""

import argparse
import copy
import ipaddress
import json
import logging
import math
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.config import Config
from language_model.model.gpt import GPTLanguageModel
from language_model.tokenizer_hf import HFTokenizer
from scripts.paths import AUTOCOMPLETE_TOKENIZER

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Must be the tokenizer the model was trained with (see pretokenize_autocomplete.py).
TOKENIZER_PATH = AUTOCOMPLETE_TOKENIZER
DEFAULT_CHECKPOINT = PROJECT_ROOT / "autocomplete_model" / "best_model.pth"
UI_FILE = PROJECT_ROOT / "ui" / "autocomplete.html"
# Under data/, which is gitignored: typed prompts are private.
DEFAULT_SENT_FILE = PROJECT_ROOT / "data" / "sent_prompts.jsonl"

MAX_TEXT_CHARS = 20_000
MAX_NEW_TOKENS = 64
MAX_TEMPERATURE = 2.0
MAX_BODY_BYTES = 1_000_000
# Most tokens of typed text after the last space (a half-typed word, an
# identifier, a path) that the model is asked to spell out and continue.
# Longer unbroken runs get no suggestion.
MAX_HEALING_TOKENS = 64
# A Host header: a name or address, or a bracketed IPv6 address, and a port
HOST_HEADER = re.compile(r"^(?:\[([0-9A-Fa-f:.]+)\]|([^\[\]:/@\s]+))(?::\d+)?$")
SENT_SHOWN = 20  # sent prompts listed by /info for the page to display


class SentPrompts:
    """The prompts the user has sent, oldest first.

    Kept in a JSONL file with the same {"text": ...} records as the training
    corpora, so they survive restarts and can be trained on later.
    """

    MIN_CHARS = 8
    MAX_ENTRIES = 5000

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path
        self._entries: List[str] = []
        self._lock = threading.Lock()
        if path is not None and path.exists():
            with open(path, "r", encoding="utf-8") as f:
                self._entries = [json.loads(line)["text"] for line in f if line.strip()]

    def __len__(self) -> int:
        return len(self._entries)

    def add(self, text: str) -> bool:
        """Record a prompt; returns False if it is too short to learn from."""
        text = text.strip()
        if len(text) < self.MIN_CHARS:
            return False
        with self._lock:
            if text in self._entries:
                self._entries.remove(text)
            self._entries.append(text)
            del self._entries[: -self.MAX_ENTRIES]
            self._save()
        return True

    def recent(self, count: int) -> List[str]:
        """The ``count`` most recently sent prompts, oldest first."""
        with self._lock:
            return self._entries[-count:]

    def clear(self) -> None:
        """Forget everything."""
        with self._lock:
            self._entries = []
            self._save()

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_name(self.path.name + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            for entry in self._entries:
                f.write(json.dumps({"text": entry}) + "\n")
        os.replace(tmp_path, self.path)


class Completer:
    """A loaded model and its tokenizer."""

    def __init__(
        self, model: GPTLanguageModel, tokenizer: Any, info: Dict[str, Any]
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.info = info
        self._token_text: Optional[List[str]] = None
        # The server is threaded, the model is not: one generation or weight
        # update at a time.
        self.lock = threading.Lock()

    @classmethod
    def load(
        cls, checkpoint_path: Path, tokenizer_path: Path, device: str
    ) -> "Completer":
        """Load a checkpoint saved by the training loop."""
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        config = Config.from_dict(checkpoint["config"])
        config.device = device

        tokenizer = HFTokenizer(str(tokenizer_path))
        tokenizer.check_fingerprint(checkpoint.get("tokenizer"), str(checkpoint_path))
        if tokenizer.vocab_size != config.vocab_size:
            raise ValueError(
                f"Tokenizer has {tokenizer.vocab_size} tokens but the model was "
                f"trained with {config.vocab_size}"
            )

        model = GPTLanguageModel(config).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])

        val_loss = checkpoint.get("best_val_loss")
        info = {
            "checkpoint": str(checkpoint_path),
            "parameters": sum(p.numel() for p in model.parameters()),
            "step": checkpoint.get("step"),
            "val_loss": val_loss,
            "val_ppl": None if val_loss is None else math.exp(min(val_loss, 20)),
            "block_size": config.block_size,
            "vocab_size": config.vocab_size,
            "device": device,
        }
        return cls(model, tokenizer, info)

    def complete(
        self,
        text: str,
        max_new_tokens: int = 12,
        temperature: float = 0.2,
        top_k: int = 5,
        min_confidence: float = 0.0,
    ) -> Dict[str, Any]:
        """Continue ``text``; a temperature of 0 picks the most likely token.

        The model reads the text up to its last word boundary and is then only
        allowed tokens that spell out what was typed after it. A half-typed
        word ("capital o") or a trailing space would otherwise reach the model
        as token sequences that never occur in training text, where a word and
        the space before it are one token.

        With ``min_confidence`` above 0 the suggestion is the most likely
        continuation, cut off before the first token the model gives less than
        that probability and then back to a whole word. An unsure model
        suggests little or nothing; what it has learned well comes out in full.
        """
        context, required = split_typed_text(text)
        healing_tokens = len(self.tokenizer.encode(required)) if required else 0
        if healing_tokens > MAX_HEALING_TOKENS:
            # Too long an unbroken run (a long URL, a hash) to finish.
            return {"completion": "", "tokens": 0, "ms": 0.0, "confidence": None}
        total_new_tokens = max_new_tokens + healing_tokens

        block_size = self.model.config.block_size
        prompt_ids = [self.tokenizer.BOS_TOKEN_ID] + self.tokenizer.encode(context)
        # Keep the newest tokens and leave room to generate inside the context.
        prompt_ids = prompt_ids[-(block_size - total_new_tokens) :]

        if temperature <= 0:
            temperature, top_k = 1.0, 1

        guide = _Guide(self, len(prompt_ids), required, min_confidence)
        device = next(self.model.parameters()).device
        start = time.perf_counter()
        with self.lock:
            output = self.model.generate(
                torch.tensor([prompt_ids], dtype=torch.long, device=device),
                max_new_tokens=total_new_tokens,
                temperature=temperature,
                top_k=top_k,
                logits_processor=guide,
                eos_token_id=self.tokenizer.EOS_TOKEN_ID,
            )
        elapsed_ms = (time.perf_counter() - start) * 1000

        new_ids = output[0, len(prompt_ids) :].tolist()
        if self.tokenizer.EOS_TOKEN_ID in new_ids:
            new_ids = new_ids[: new_ids.index(self.tokenizer.EOS_TOKEN_ID)]

        # Decode prompt and continuation together: tokens only decode to the
        # right bytes in context.
        prefix = self.tokenizer.decode(prompt_ids, skip_special_tokens=True)
        full = self.tokenizer.decode(prompt_ids + new_ids, skip_special_tokens=True)
        generated = full[len(prefix) :]
        # Nothing to suggest if the model could not spell out what was typed.
        completion = (
            generated[len(required) :] if generated.startswith(required) else ""
        )
        if guide.stopped_mid_word:
            # Do not leave half a word the model was unsure how to finish.
            completion = completion[: max(completion.rfind(" "), 0)]

        return {
            "completion": completion,
            "tokens": len(new_ids),
            "ms": round(elapsed_ms, 1),
            "confidence": (
                round(min(guide.confidences), 3) if guide.confidences else None
            ),
        }

    def token_texts(self) -> List[str]:
        """The text of every token id (decoded once, on first use)."""
        if self._token_text is None:
            special = {self.tokenizer.BOS_TOKEN_ID, self.tokenizer.EOS_TOKEN_ID}
            self._token_text = [
                "" if token_id in special else self.tokenizer.decode([token_id])
                for token_id in range(self.model.config.vocab_size)
            ]
        return self._token_text


class _Guide:
    """Steers one generation: spell out the typed text, then stop when unsure.

    Used as the model's logits processor. ``confidences`` collects the
    probability of every token it let through.
    """

    def __init__(
        self,
        completer: Completer,
        prompt_len: int,
        required: str,
        min_confidence: float,
    ) -> None:
        self.token_texts = completer.token_texts()
        self.eos_token_id = completer.tokenizer.EOS_TOKEN_ID
        self.prompt_len = prompt_len
        self.required = required
        self.min_confidence = min_confidence
        self.confidences: List[float] = []
        self.stopped_mid_word = False

    def __call__(self, idx: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        generated = "".join(
            self.token_texts[i] for i in idx[0, self.prompt_len :].tolist()
        )
        remaining = self.required[len(generated) :]
        if remaining:
            logits = self._spell(logits, remaining)
        if self.min_confidence <= 0:
            return logits

        probability, token_id = F.softmax(logits[0], dim=-1).max(dim=-1)
        token_text = self.token_texts[int(token_id)]
        if probability.item() < self.min_confidence:
            self.stopped_mid_word = token_text[:1].isalnum()
            token_id = torch.tensor(self.eos_token_id)
        elif len(token_text) > len(remaining):
            # Only characters beyond what was typed are predictions.
            self.confidences.append(probability.item())
        only = torch.full_like(logits, float("-inf"))
        only[:, int(token_id)] = 0.0
        return only

    def _spell(self, logits: torch.Tensor, remaining: str) -> torch.Tensor:
        """Allow only tokens that continue the characters still to be spelled."""
        # A token may finish the remaining characters (and run past them) or
        # cover only the first part of them.
        allowed = [
            token_id
            for token_id, token_text in enumerate(self.token_texts)
            if token_text
            and (token_text.startswith(remaining) or remaining.startswith(token_text))
        ]
        if not allowed:
            return logits
        constrained = torch.full_like(logits, float("-inf"))
        constrained[:, allowed] = logits[:, allowed]
        return constrained


def split_typed_text(text: str) -> Tuple[str, str]:
    """Split typed text at its last word boundary.

    Returns (context, required): the part the model reads, and the characters
    typed after it that the model's continuation has to start with.
    """
    cut = len(text)
    while cut > 0 and not text[cut - 1].isspace():
        cut -= 1
    context = text[:cut].rstrip(" ")
    return context, text[len(context) :]


class RecentLearner:
    """Keeps a working copy of the model adapted to recently sent prompts.

    This is dynamic evaluation: every time the recent prompts change, the copy
    restarts from the trained weights and is fine-tuned on them for a few
    steps. Because it always restarts from the same weights, changes cannot
    accumulate, a prompt stops influencing suggestions once it leaves the
    recent window, and forgetting is a reset.

    Fine-tuning on a handful of sentences pulls the whole model towards them,
    so two things hold it back: training stops as soon as the prompts are
    learned, and a distillation term keeps the copy's predictions close to the
    original model's on text sampled from that model. Even so each learned
    prompt costs some accuracy elsewhere, which is why the window is small.
    """

    RECENT_PROMPTS = 3
    LEARNING_RATE = 1e-3
    MAX_STEPS = 30
    TARGET_LOSS = 0.5  # mean loss per token at which the prompts count as learned
    ANCHOR_SEQUENCES = 16
    ANCHOR_TOKENS = 32
    ANCHOR_WEIGHT = 4.0

    def __init__(self, base: Completer) -> None:
        self.base = base
        self.adapted = Completer(copy.deepcopy(base.model), base.tokenizer, base.info)

        model = base.model
        device = next(model.parameters()).device
        start = torch.full(
            (self.ANCHOR_SEQUENCES, 1),
            base.tokenizer.BOS_TOKEN_ID,
            dtype=torch.long,
            device=device,
        )
        length = min(self.ANCHOR_TOKENS, model.config.block_size - 1)
        # generate() runs in inference mode; clone to use the tokens in training.
        self._anchor = model.generate(start, max_new_tokens=length, top_k=50).clone()
        with torch.no_grad():
            anchor_logits, _ = model(self._anchor[:, :-1])
        self._anchor_log_probs = F.log_softmax(anchor_logits.float(), dim=-1)

    def reset(self) -> None:
        """Drop everything learned: the working copy equals the trained model."""
        with self.adapted.lock:
            self.adapted.model.load_state_dict(self.base.model.state_dict())

    def learn(self, prompts: List[str]) -> Dict[str, Any]:
        """Re-adapt the working copy to ``prompts`` (the recent window)."""
        start = time.perf_counter()
        model = self.adapted.model
        steps = 0
        with self.adapted.lock:
            model.load_state_dict(self.base.model.state_dict())
            if prompts:
                inputs, targets = self._batch(prompts)
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=self.LEARNING_RATE, weight_decay=0.0
                )
                model.train()
                while steps < self.MAX_STEPS:
                    _, loss = model(inputs, targets)
                    if loss.item() <= self.TARGET_LOSS:
                        break
                    loss = loss + self.ANCHOR_WEIGHT * self._drift(model)
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    steps += 1
                model.eval()
        return {
            "prompts": len(prompts),
            "steps": steps,
            "ms": round((time.perf_counter() - start) * 1000, 1),
        }

    def _batch(self, prompts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pad the prompts into one batch; padded positions carry no loss."""
        tokenizer = self.base.tokenizer
        block_size = self.base.model.config.block_size
        sequences = [
            ([tokenizer.BOS_TOKEN_ID] + tokenizer.encode(prompt))[:block_size]
            + [tokenizer.EOS_TOKEN_ID]
            for prompt in prompts
        ]
        width = max(len(sequence) for sequence in sequences) - 1
        device = next(self.base.model.parameters()).device
        inputs = torch.full(
            (len(sequences), width),
            tokenizer.EOS_TOKEN_ID,
            dtype=torch.long,
            device=device,
        )
        targets = torch.full(
            (len(sequences), width), -100, dtype=torch.long, device=device
        )
        for row, sequence in enumerate(sequences):
            inputs[row, : len(sequence) - 1] = torch.tensor(sequence[:-1])
            targets[row, : len(sequence) - 1] = torch.tensor(sequence[1:])
        return inputs, targets

    def _drift(self, model: GPTLanguageModel) -> torch.Tensor:
        """How far the copy's predictions on the anchor text are from the original's."""
        logits, _ = model(self._anchor[:, :-1])
        divergence = F.kl_div(
            F.log_softmax(logits.float(), dim=-1),
            self._anchor_log_probs,
            log_target=True,
            reduction="batchmean",
        )
        return divergence / self._anchor_log_probs.shape[1]


def parse_request(payload: Any) -> Dict[str, Any]:
    """Validate a /complete request body; raises ValueError with the reason."""
    if not isinstance(payload, dict):
        raise ValueError("body must be a JSON object")

    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("'text' must be a non-empty string")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"'text' is longer than {MAX_TEXT_CHARS} characters")

    max_new_tokens = payload.get("max_new_tokens", 12)
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
        raise ValueError(
            f"'max_new_tokens' must be an integer from 1 to {MAX_NEW_TOKENS}"
        )

    temperature = payload.get("temperature", 0.2)
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not 0 <= temperature <= MAX_TEMPERATURE
    ):
        raise ValueError(f"'temperature' must be a number from 0 to {MAX_TEMPERATURE}")

    top_k = payload.get("top_k", 5)
    if type(top_k) is not int or top_k < 1:
        raise ValueError("'top_k' must be a positive integer")

    min_confidence = payload.get("min_confidence", 0.0)
    if (
        isinstance(min_confidence, bool)
        or not isinstance(min_confidence, (int, float))
        or not 0 <= min_confidence <= 1
    ):
        raise ValueError("'min_confidence' must be a number from 0 to 1")

    use_learned = payload.get("use_learned", True)
    if not isinstance(use_learned, bool):
        raise ValueError("'use_learned' must be true or false")

    return {
        "text": text,
        "max_new_tokens": max_new_tokens,
        "temperature": float(temperature),
        "top_k": top_k,
        "min_confidence": float(min_confidence),
        "use_learned": use_learned,
    }


def parse_remember_request(payload: Any) -> str:
    """Validate a /remember request body; raises ValueError with the reason."""
    if not isinstance(payload, dict):
        raise ValueError("body must be a JSON object")
    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("'text' must be a non-empty string")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"'text' is longer than {MAX_TEXT_CHARS} characters")
    return text


def suggest(
    learner: RecentLearner, use_learned: bool, **generation: Any
) -> Dict[str, Any]:
    """Complete with the adapted model, or with the trained model as it was."""
    completer = learner.adapted if use_learned else learner.base
    source = "adapted" if use_learned else "base"
    return {**completer.complete(**generation), "source": source}


def make_handler(learner: RecentLearner, sent: SentPrompts, ui_file: Path) -> type:
    """Build the request handler class bound to one model and its sent prompts."""

    def info() -> Dict[str, Any]:
        return {
            **learner.base.info,
            "sent_prompts": len(sent),
            "recent_prompts": learner.RECENT_PROMPTS,
            "sent": sent.recent(SENT_SHOWN),
        }

    class Handler(BaseHTTPRequestHandler):
        def _same_site(self) -> bool:
            """Whether the request can only have come from this server's own page.

            A page on another site can make the browser post here, which shows
            up as a foreign Origin, or point a hostname of its own at this
            machine to read the replies (DNS rebinding), which shows up as a
            Host that is a name rather than an address. So the server answers
            only to ``localhost`` and to IP addresses.
            """
            host = self.headers.get("Host", "")
            parsed = HOST_HEADER.match(host)
            if parsed is None:
                return False
            name = parsed.group(1) or parsed.group(2)
            if name != "localhost":
                try:
                    ipaddress.ip_address(name)
                except ValueError:
                    return False
            origin = self.headers.get("Origin")
            return origin is None or origin in (f"http://{host}", f"https://{host}")

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

        def do_GET(self) -> None:
            if not self._same_site():
                self._send_json(403, {"error": "forbidden"})
            elif self.path in ("/", "/index.html"):
                self._send(200, ui_file.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/info":
                self._send_json(200, info())
            else:
                self._send_json(404, {"error": "not found"})

        def _read_json(self) -> Any:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY_BYTES:
                raise ValueError("missing or oversized request body")
            return json.loads(self.rfile.read(length))

        def do_POST(self) -> None:
            if not self._same_site():
                self._send_json(403, {"error": "forbidden"})
                return
            try:
                if self.path == "/complete":
                    request = parse_request(self._read_json())
                    self._send_json(200, suggest(learner, **request))
                elif self.path == "/remember":
                    remembered = sent.add(parse_remember_request(self._read_json()))
                    learning = (
                        learner.learn(sent.recent(learner.RECENT_PROMPTS))
                        if remembered
                        else None
                    )
                    self._send_json(
                        200,
                        {
                            "remembered": remembered,
                            "sent_prompts": len(sent),
                            "learning": learning,
                        },
                    )
                elif self.path == "/forget":
                    sent.clear()
                    learner.reset()
                    self._send_json(200, {"sent_prompts": 0})
                else:
                    self._send_json(404, {"error": "not found"})
            except (ValueError, UnicodeDecodeError) as error:
                self._send_json(400, {"error": str(error)})

        def log_message(self, format: str, *args: Any) -> None:
            logger.debug("%s - %s", self.address_string(), format % args)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the autocomplete test UI")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--sent-file",
        type=Path,
        default=DEFAULT_SENT_FILE,
        help="Where sent prompts are kept between runs",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Device to run on. CPU is the fastest choice for one-token-at-a-time "
        "decoding of small models.",
    )
    args = parser.parse_args()

    if not args.checkpoint.exists():
        logger.error(f"Checkpoint not found: {args.checkpoint}")
        logger.error(
            "Train one with scripts/train_autocomplete.py or pass --checkpoint."
        )
        sys.exit(1)

    completer = Completer.load(args.checkpoint, args.tokenizer, args.device)
    logger.info(
        f"Loaded {completer.info['parameters']:,} parameters from {args.checkpoint} "
        f"(step {completer.info['step']}, val loss {completer.info['val_loss']})"
    )

    sent = SentPrompts(args.sent_file)
    learner = RecentLearner(completer)
    learning = learner.learn(sent.recent(learner.RECENT_PROMPTS))
    logger.info(
        f"{len(sent)} sent prompts in {args.sent_file}; adapted to the last "
        f"{learning['prompts']} in {learning['steps']} steps"
    )

    server = ThreadingHTTPServer(
        (args.host, args.port), make_handler(learner, sent, UI_FILE)
    )
    logger.info(f"Autocomplete UI: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Stopping")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
