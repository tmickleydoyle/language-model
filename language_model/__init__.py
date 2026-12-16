"""A decoder-only transformer that scales from 2M to 2T parameters.

The package holds the model, its configuration and scale ladder, the
step-based training loop and the datasets it reads. The scripts built on it
(data, tokenizer, training, evaluation, serving, export) live in ``scripts/``.
"""

from .config import SCALE_LADDER, Config
from .model import GPTLanguageModel

__version__ = "0.2.0"

__all__ = [
    "SCALE_LADDER",
    "Config",
    "GPTLanguageModel",
    "__version__",
]
