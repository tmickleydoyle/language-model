"""Where the scripts look for the tokenizer by default.

A model only works with the tokenizer its training data was encoded with, so
every script takes its default from here. The code model has a tokenizer, data
and checkpoints of its own.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Trained by scripts/train_autocomplete_tokenizer.py
AUTOCOMPLETE_TOKENIZER = PROJECT_ROOT / "models" / "tokenizer_autocomplete_16k"
AUTOCOMPLETE_VOCAB_SIZE = 16000

# Trained by train_autocomplete_tokenizer.py --code-tokens
CODE_TOKENIZER = PROJECT_ROOT / "models" / "tokenizer_code"
CODE_DATA = PROJECT_ROOT / "data" / "code"
CODE_TOKENS = PROJECT_ROOT / "data" / "tokenized_code"
CODE_MODEL = PROJECT_ROOT / "code_model"

# Published models, downloaded by import_hf_model.py
PRETRAINED_MODELS = PROJECT_ROOT / "models" / "pretrained"
