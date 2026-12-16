#!/usr/bin/env python3
"""Serve an autocomplete model to a local browser UI.

Loads a checkpoint trained by train_autocomplete.py and answers completion
requests from ui/autocomplete.html. Standard library only; binds to localhost.

Prompts sent from the UI are remembered (see TypedMemory) and suggested before
the model is asked, so the page learns what you type without any training.

Usage:
  python scripts/serve_autocomplete.py --checkpoint autocomplete_model_small/best_model.pth
  # then open http://127.0.0.1:8765
"""

import argparse
import json
import logging
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Config  # noqa: E402
from src.model.gpt import ModernGPTLanguageModel  # noqa: E402
from src.tokenizer_hf import HFTokenizer  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Must be the tokenizer the model was trained with (see pretokenize_autocomplete.py).
TOKENIZER_PATH = PROJECT_ROOT / "models" / "tokenizer_autocomplete_16k"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "autocomplete_model" / "best_model.pth"
UI_FILE = PROJECT_ROOT / "ui" / "autocomplete.html"
# Under data/, which is gitignored: typed prompts are private.
DEFAULT_MEMORY_FILE = PROJECT_ROOT / "data" / "typed_memory.jsonl"

MAX_TEXT_CHARS = 20_000
MAX_NEW_TOKENS = 64
MAX_TEMPERATURE = 2.0
MAX_BODY_BYTES = 1_000_000


class TypedMemory:
    """Prompts the user has sent, suggested again when they start retyping them.

    This is how the UI learns in real time: a prompt is stored once and is
    available immediately, with no gradient step and no effect on the model.
    A suggestion is made when the text being typed ends with the beginning of
    some part of a remembered prompt; the longest such match wins, then the
    most recent prompt.

    Entries are kept in a JSONL file with the same {"text": ...} records as the
    training corpora, so they survive restarts and can be trained on later.
    """

    MIN_MATCH_CHARS = 8
    MATCH_WINDOW_CHARS = 200
    MAX_SUGGESTION_CHARS = 120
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
        """Remember a prompt; returns False if it is too short to be useful."""
        text = text.strip()
        if len(text) < self.MIN_MATCH_CHARS:
            return False
        with self._lock:
            if text in self._entries:
                self._entries.remove(text)
            self._entries.append(text)
            del self._entries[: -self.MAX_ENTRIES]
            self._save()
        return True

    def clear(self) -> None:
        """Forget everything."""
        with self._lock:
            self._entries = []
            self._save()

    def suggest(self, text: str) -> Optional[str]:
        """Continuation of ``text`` from a remembered prompt, if one matches."""
        lowered = text.lower()
        first = max(0, len(text) - self.MATCH_WINDOW_CHARS)
        with self._lock:
            entries = list(reversed(self._entries))
        # Earlier starts are longer matches, so the first hit is the best one.
        for start in range(first, len(text) - self.MIN_MATCH_CHARS + 1):
            if not _starts_word(text, start):
                continue
            suffix = lowered[start:]
            for entry in entries:
                continuation = _continuation(entry, suffix)
                if continuation:
                    return continuation[: self.MAX_SUGGESTION_CHARS]
        return None

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_name(self.path.name + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            for entry in self._entries:
                f.write(json.dumps({"text": entry}) + "\n")
        os.replace(tmp_path, self.path)


def _starts_word(text: str, index: int) -> bool:
    """Whether a word begins at ``index`` (matches never start mid-word)."""
    return not text[index].isspace() and (index == 0 or text[index - 1].isspace())


def _continuation(entry: str, lowered_suffix: str) -> Optional[str]:
    """What follows ``lowered_suffix`` in ``entry``, matched at a word start."""
    lowered_entry = entry.lower()
    at = lowered_entry.find(lowered_suffix)
    while at >= 0:
        end = at + len(lowered_suffix)
        if _starts_word(entry, at) and end < len(entry):
            return entry[end:]
        at = lowered_entry.find(lowered_suffix, at + 1)
    return None


class Completer:
    """A loaded model and its tokenizer."""

    def __init__(
        self, model: ModernGPTLanguageModel, tokenizer: Any, info: Dict[str, Any]
    ) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.info = info
        # The server is threaded, the model is not: one generation at a time.
        self._lock = threading.Lock()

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
        if tokenizer.vocab_size != config.vocab_size:
            raise ValueError(
                f"Tokenizer has {tokenizer.vocab_size} tokens but the model was "
                f"trained with {config.vocab_size}"
            )

        model = ModernGPTLanguageModel(config).to(device)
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
    ) -> Dict[str, Any]:
        """Continue ``text``; a temperature of 0 picks the most likely token."""
        # A prompt ending in spaces tokenizes to a lone space token the model
        # never saw before a word (training text has the space fused to the
        # next word). Complete the text without them and drop the space the
        # model then supplies itself.
        stripped = text.rstrip(" ")
        typed_spaces = len(text) - len(stripped)

        block_size = self.model.config.block_size
        prompt_ids = [self.tokenizer.BOS_TOKEN_ID] + self.tokenizer.encode(stripped)
        # Keep the newest tokens and leave room to generate inside the context.
        prompt_ids = prompt_ids[-(block_size - max_new_tokens) :]

        if temperature <= 0:
            temperature, top_k = 1.0, 1

        device = next(self.model.parameters()).device
        start = time.perf_counter()
        with self._lock:
            output = self.model.generate(
                torch.tensor([prompt_ids], dtype=torch.long, device=device),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
            )
        elapsed_ms = (time.perf_counter() - start) * 1000

        new_ids = output[0, len(prompt_ids) :].tolist()
        if self.tokenizer.EOS_TOKEN_ID in new_ids:
            new_ids = new_ids[: new_ids.index(self.tokenizer.EOS_TOKEN_ID)]

        # Decode prompt and continuation together: tokens only decode to the
        # right bytes in context.
        prefix = self.tokenizer.decode(prompt_ids, skip_special_tokens=True)
        full = self.tokenizer.decode(prompt_ids + new_ids, skip_special_tokens=True)
        completion = full[len(prefix) :]

        leading_spaces = len(completion) - len(completion.lstrip(" "))
        completion = completion[min(typed_spaces, leading_spaces) :]

        return {
            "completion": completion,
            "tokens": len(new_ids),
            "ms": round(elapsed_ms, 1),
        }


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

    use_memory = payload.get("use_memory", True)
    if not isinstance(use_memory, bool):
        raise ValueError("'use_memory' must be true or false")

    return {
        "text": text,
        "max_new_tokens": max_new_tokens,
        "temperature": float(temperature),
        "top_k": top_k,
        "use_memory": use_memory,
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
    completer: Completer, memory: TypedMemory, use_memory: bool, **generation: Any
) -> Dict[str, Any]:
    """Suggest from memory when a remembered prompt matches, else from the model."""
    if use_memory:
        start = time.perf_counter()
        remembered = memory.suggest(generation["text"])
        if remembered is not None:
            return {
                "completion": remembered,
                "tokens": 0,
                "ms": round((time.perf_counter() - start) * 1000, 1),
                "source": "memory",
            }
    return {**completer.complete(**generation), "source": "model"}


def make_handler(completer: Completer, memory: TypedMemory, ui_file: Path) -> type:
    """Build the request handler class bound to one loaded model and memory."""

    class Handler(BaseHTTPRequestHandler):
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
            if self.path in ("/", "/index.html"):
                self._send(200, ui_file.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/info":
                self._send_json(200, {**completer.info, "memory_entries": len(memory)})
            else:
                self._send_json(404, {"error": "not found"})

        def _read_json(self) -> Any:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY_BYTES:
                raise ValueError("missing or oversized request body")
            return json.loads(self.rfile.read(length))

        def do_POST(self) -> None:
            try:
                if self.path == "/complete":
                    request = parse_request(self._read_json())
                    self._send_json(200, suggest(completer, memory, **request))
                elif self.path == "/remember":
                    remembered = memory.add(parse_remember_request(self._read_json()))
                    self._send_json(
                        200, {"remembered": remembered, "memory_entries": len(memory)}
                    )
                elif self.path == "/forget":
                    memory.clear()
                    self._send_json(200, {"memory_entries": 0})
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
        "--memory-file",
        type=Path,
        default=DEFAULT_MEMORY_FILE,
        help="Where sent prompts are remembered between runs",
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

    memory = TypedMemory(args.memory_file)
    logger.info(
        f"Remembering sent prompts in {args.memory_file} ({len(memory)} so far)"
    )

    server = ThreadingHTTPServer(
        (args.host, args.port), make_handler(completer, memory, UI_FILE)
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
