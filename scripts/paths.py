"""Where the scripts look for the tokenizer by default.

A model only works with the tokenizer its training data was encoded with, so
every script takes its default from here.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Trained by scripts/train_autocomplete_tokenizer.py
AUTOCOMPLETE_TOKENIZER = PROJECT_ROOT / "models" / "tokenizer_autocomplete_16k"
AUTOCOMPLETE_VOCAB_SIZE = 16000
