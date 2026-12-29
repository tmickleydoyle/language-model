# Contributing

Issues and pull requests are welcome.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,onnx,llama]"
```

Without `llama` the tests that compare an exported model with transformers'
own Llama and read its GGUF file back are skipped.

## Before opening a pull request

```bash
ruff check . && ruff format --check .
mypy
pytest
```

CI runs the same four commands on Python 3.10 and 3.13.

## How changes reach `main`

Nobody pushes to `main`. Every change goes through a pull request.

- CI has to pass. Nobody can bypass this, admins included.
- A code owner (`.github/CODEOWNERS`) has to approve, after the last commit.
  Repository admins may merge their own pull request without a second reviewer.

Force-pushes to `main` and deleting it are blocked. Workflows may only use
actions published by GitHub, pinned to a commit.

## Conventions

- `language_model/` is the library: typed, covered by tests, no side effects on
  import. `Config` describes the model and its device; training settings go
  into `TrainConfig`.
- `scripts/` are entry points. Apart from the server they are not run by the
  tests, so `tests/test_scripts.py` checks them statically: imports resolve, `Config`
  fields exist, and every script path and flag shown in the docs is real.
- A change to the model that alters what a checkpoint means needs a new
  `ARCH_VERSION`, so older checkpoints are refused instead of misread.
- A model without QK-norm is a Llama, and has to stay one: it is what lets a
  trained model leave this repository. `tests/test_code_scripts.py` loads an
  export into transformers and compares the logits.
- A code model's prompts are built in one place,
  `language_model/data/code_samples.py`, for training, evaluation and use
  alike, and match what llama.cpp builds. Change them there or not at all.
- The pictures in `docs/` are part of the explanation. If the code they draw
  changes, they change with it.
- Checkpoints hold tensors and plain values only, and every `torch.load` passes
  `weights_only=True`. Do not put objects in a checkpoint.
- Never commit data, tokenizers, checkpoints, exports or logs. `.gitignore`
  covers the places the scripts write to.
- Numbers in the README are measurements. Change one only with a new
  measurement.

## Maintainers

The protections above are settings on GitHub, kept as code in
`.github/rulesets/` and `.github/protect-repo.sh`. After changing
either, or after changing the repository's visibility, run:

```bash
.github/protect-repo.sh
```
