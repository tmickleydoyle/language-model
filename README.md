# language-model

A decoder-only transformer in PyTorch with one block design from 2 million to
2 trillion parameters, a training loop that resumes where it stopped, and a
prompt autocomplete that learns from what you send it.

![The autocomplete suggests "f the" for "The capital o". After the prompt "what is the capital of Ohio?" is sent, the same typing gets "f Ohio".](demo/autocomplete-learning.gif)

No trained weights are included. Everything below trains from scratch, on a
laptop if that is what you have.

## Train a model on Hugging Face data

Python 3.10 or newer.

```bash
git clone https://github.com/tmickleydoyle/language-model.git
cd language-model
python -m venv .venv && source .venv/bin/activate
pip install -e ".[data]"
```

Five commands take you from a dataset on the Hugging Face Hub to a model you
can type to. This example uses
[roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories):

```bash
# 1. Get the text: 100,000 stories, streamed from the Hub
python scripts/download_hf_dataset.py roneneldan/TinyStories --column text --rows 100000

# 2. Learn a 16,000-token vocabulary from it
python scripts/train_autocomplete_tokenizer.py

# 3. Encode the text as token files
python scripts/pretokenize_autocomplete.py

# 4. Train a 2.8M-parameter model
python scripts/train_autocomplete.py --scale 2M --max-steps 2000 \
    --grad-accum-steps 1 --muon-lr 2e-3 --adamw-lr 1e-3 --eval-interval 500

# 5. Type to it at http://127.0.0.1:8765
python scripts/serve_autocomplete.py
```

| Step | Reads | Writes |
|------|-------|--------|
| 1 | the dataset on the Hub | `data/autocomplete/train.jsonl`, `val.jsonl` (90/10) |
| 2 | `data/autocomplete/` | `models/tokenizer_autocomplete_16k/tokenizer.json` |
| 3 | the text and the tokenizer | `data/tokenized_autocomplete/train.bin`, `val.bin`, `meta.json` |
| 4 | the token files | `autocomplete_model/best_model.pth`, `latest_checkpoint.pth`, `metrics.json`, `training.log` |
| 5 | `autocomplete_model/best_model.pth` | nothing, until you send it prompts |

Steps 1 to 3 take about a minute. Step 4 takes about 20 minutes on an
Apple-silicon laptop CPU and logs the validation loss every 500 steps:

```
step 500 | val loss 2.9787 (ppl 19.66)
step 1,000 | val loss 2.6398 (ppl 14.01)
step 1,500 | val loss 2.4894 (ppl 12.05)
step 2,000 | val loss 2.4283 (ppl 11.34)
```

In step 5, typing "Once upon a time, there was a little" gets
" girl named Lily. She loved to" in gray. Tab accepts it.

In step 4, `--scale 2M` picks the smallest model and the other flags are a
recipe for a short run: 2,000 updates of 16 sequences, higher learning rates
than the defaults, validation every 500 steps. If the run is interrupted, run
the same command again: it continues from `latest_checkpoint.pth`, which is
written every 500 steps.

### Train on something else

**Another Hugging Face dataset.** Only step 1 changes. Name the dataset, the
column that holds the text and, if the dataset has several configurations,
which one:

```bash
python scripts/download_hf_dataset.py wikimedia/wikipedia --config 20231101.simple \
    --column text --rows 50000
```

**Your own text.** Skip step 1 and write `data/autocomplete/train.jsonl` and
`val.jsonl` yourself, one JSON object per line: `{"text": "..."}`.

**A second model.** A model only works with the tokenizer its data was encoded
with, so step 2 refuses to replace an existing tokenizer. Give the second model
its own directories with `--output-dir`, `--data-dir` and `--tokenizer`, the
way [the model in the recording](#the-model-in-the-recording) does.

### Train something bigger

`--scale` picks the model: `2M`, `20M`, `200M` and up (see the
[scale ladder](#scale-ladder)). Leave it out for the 19M autocomplete preset.
A bigger model wants more data and more steps: raise `--rows` and
`--max-steps`, and for runs of tens of thousands of steps leave out the two
learning-rate flags to use the defaults (`2e-4` and `3e-5`).

The script trains on a GPU when it finds one (CUDA, then Apple MPS) and on the
CPU otherwise; `--device cpu` forces the CPU. The numbers in this README were
measured on a CPU.

| Flag | Effect |
|------|--------|
| `--scale 2M` ... `2T` | The model: a rung of the scale ladder |
| `--max-steps N` | Number of updates |
| `--batch-size N`, `--grad-accum-steps N` | Sequences per batch, and batches per update; a sequence is as long as the model's context |
| `--muon-lr`, `--adamw-lr` | Learning rates for the weight matrices and for embeddings and norms |
| `--precision auto\|fp32\|bf16\|fp16` | Mixed precision; `auto` picks bf16 on CUDA and fp32 elsewhere |
| `--no-chunked-loss` | Hold the logits of the whole batch: a few percent faster, more memory |
| `--gradient-checkpointing` | Recompute block activations in backward: far less memory, slower steps |
| `--compile` | `torch.compile` the model |
| `--init-from PATH` | Start a new run from another checkpoint's weights |
| `--data-dir`, `--output-dir`, `--tokenizer` | Where to read tokens and write checkpoints |

`python scripts/train_autocomplete.py --help` lists every flag. Under
`torchrun --nproc_per_node N` the same command trains with
`DistributedDataParallel`.

`scripts/download_autocomplete_data.py` builds the corpus the defaults are sized
for: about 7.4M coding prompts, 1.06B tokens, a long download. Without flags,
step 4 then trains the 19M preset for 94,500 updates.

### The model in the recording

The recording at the top ([video](demo/autocomplete-learning.mp4)) shows the
same 2.8M-parameter model trained on prompts people type to coding assistants,
about 130K of them drawn from six Hugging Face datasets:

```bash
python scripts/download_small_data.py
python scripts/train_autocomplete_tokenizer.py --data-dir data/autocomplete_small \
    --output-dir models/tokenizer_small
python scripts/pretokenize_autocomplete.py --data-dir data/autocomplete_small \
    --output-dir data/tokenized_autocomplete_small --tokenizer models/tokenizer_small
python scripts/train_autocomplete.py --scale 2M --tokenizer models/tokenizer_small \
    --data-dir data/tokenized_autocomplete_small --output-dir autocomplete_model_small \
    --max-steps 4500 --grad-accum-steps 1 --muon-lr 2e-3 --adamw-lr 1e-3 \
    --warmup-ratio 0.03 --label-smoothing 0 \
    --eval-interval 500 --eval-batches 25 --checkpoint-interval 250
python scripts/serve_autocomplete.py --checkpoint autocomplete_model_small/best_model.pth \
    --tokenizer models/tokenizer_small
```

Training took 37 minutes on an Apple-silicon laptop CPU and reached a
validation loss of 2.42. To make it finish everyday English as well, continue
it on Simple English Wikipedia, SQuAD questions and Alpaca instructions:

```bash
python scripts/download_english_data.py --prompts-dir data/autocomplete_small
python scripts/pretokenize_autocomplete.py --data-dir data/autocomplete_general \
    --output-dir data/tokenized_autocomplete_general --tokenizer models/tokenizer_small
python scripts/train_autocomplete.py --scale 2M --tokenizer models/tokenizer_small \
    --init-from autocomplete_model_small/best_model.pth \
    --data-dir data/tokenized_autocomplete_general --output-dir autocomplete_model_general \
    --max-steps 4500 --grad-accum-steps 1 --muon-lr 2e-3 --adamw-lr 1e-3 \
    --warmup-ratio 0.03 --label-smoothing 0 \
    --eval-interval 500 --eval-batches 25 --checkpoint-interval 250
python scripts/serve_autocomplete.py --checkpoint autocomplete_model_general/best_model.pth \
    --tokenizer models/tokenizer_small
```

## The autocomplete

`scripts/serve_autocomplete.py` serves `ui/autocomplete.html` with the
standard library only.

- **Suggestions.** The continuation appears inline as you type; Tab accepts it,
  Esc dismisses it. A half-typed word is continued: the model reads up to the
  last word boundary and may only produce tokens that spell out what was typed
  after it.
- **Confidence.** A suggestion stops before the first token the model gives less
  than 50% probability (adjustable under Settings), so an unsure model suggests
  a word or nothing rather than a guess.
- **Learning.** Enter sends the prompt and the model learns from it: a working
  copy is fine-tuned for at most 30 steps on the three most recently sent
  prompts, always restarting from the trained weights, in about a second on a
  CPU. After "what is the capital of Ohio?", typing "The capital o" suggests
  "f Ohio", and so does asking in different words. Suggestions that come from
  what it learned are marked "Personal".
- **Control.** "Learn from these" switches between the adapted and the trained
  model; "Forget all" resets it.

This is the model's own prediction, not a lookup of earlier prompts, so learning
moves the whole model a little. Two things keep that in check: training stops as
soon as the prompt is learned, and a second loss term holds the model's
predictions on text it generated itself close to what they were. Measured on
held-out prompts with the 2.8M model, one learned prompt costs about 0.05 loss
and eight cost about 0.2; without those two guards, 32 training steps cost 0.63.

Sent prompts are stored in plain text in `data/sent_prompts.jsonl`.

## The model

One block is used at every size; only the numbers in the config change.

- Pre-norm residual blocks with RMSNorm
- Grouped-query attention with QK-norm, through PyTorch's fused
  `scaled_dot_product_attention`
- Rotary position embeddings, one table shared by all layers
- SwiGLU feed-forward, or a mixture of SwiGLU experts for the largest models
- Tied input and output embeddings
- A key/value cache for generation, and optional gradient checkpointing and a
  chunked loss to cut training memory

```python
import torch
from language_model import Config, GPTLanguageModel

config = Config.scale_preset("2M", device="cpu")
model = GPTLanguageModel(config)

tokens = torch.randint(0, config.vocab_size, (1, 16))
logits, loss = model(tokens, targets=tokens)
longer = model.generate(tokens, max_new_tokens=20, temperature=0.8, top_k=40)

config.parameter_count()  # {"total": ..., "active": ..., "embedding": ...}
```

`Config` describes the model and the device it runs on; training settings live
in the trainer's `TrainConfig`. Unknown fields raise, in the constructor and on
assignment, and constructing a `Config` has no side effects.

### Scale ladder

`Config.scale_preset(name)` returns the shape for one rung:

| Rung | Width | Layers | Heads (q/kv) | Context | Feed-forward | Parameters |
|------|-------|--------|--------------|---------|--------------|------------|
| 2M   | 128   | 4      | 4 / 1        | 512     | dense        | 1.8M  |
| 20M  | 384   | 9      | 6 / 2        | 512     | dense        | 20.3M |
| 200M | 1024  | 16     | 16 / 4       | 2048    | dense        | 210M  |
| 2B   | 2304  | 32     | 36 / 9       | 4096    | dense        | 1.93B |
| 20B  | 5120  | 70     | 40 / 10      | 8192    | dense        | 20.0B |
| 200B | 6144  | 64     | 48 / 12      | 16384   | 32 experts, 2 active  | 200B (18.9B active) |
| 2T   | 8192  | 96     | 64 / 16      | 32768   | 128 experts, 8 active | 1.99T (141B active) |

The counts assume each rung's own vocabulary; the training script replaces it
with the tokenizer's, which is why the 2M rung has 2.8M parameters above.

## Training loop

`language_model/training/lm_trainer.py` is a step-based loop over memory-mapped
token files. It uses Muon for the weight matrices and AdamW for embeddings and
norms, writes checkpoints atomically, and a resumed run continues with the same
batches it would have seen. Every field of its `TrainConfig` is a flag of
`scripts/train_autocomplete.py`.

## Measured

All on a laptop CPU.

| | |
|---|---|
| 2.8M model, TinyStories, 2,000 updates of 16 x 512 tokens | validation loss 2.43 in about 20 minutes |
| 2.8M model, coding prompts, 4,500 updates of 16 x 512 tokens | validation loss 2.42 in 37 minutes |
| Same model continued on English and coding prompts | validation loss 3.07 (English 3.46, coding 2.52) |
| Generation at a 480-token context, with the key/value cache | 9.5 ms per token |
| Peak training memory at 16 x 512 tokens | 4.84 GiB holding all logits, 3.43 GiB with the chunked loss (4% slower), 1.43 GiB with gradient checkpointing as well (16% slower) |

The architecture replaced an earlier one that is still in the git history. On
the same data and recipe for 100 steps, validation loss went from 8.44 to 6.19,
training throughput from 4,293 to 4,903 tokens per second, and generation from
52.0 to 9.5 ms per token.

## Evaluation and export

```bash
# Validation perplexity and sample completions
python scripts/eval_autocomplete.py

# 25 coding prompts that are in none of the training sets
python scripts/eval_autocomplete_unseen.py

# ONNX, full precision and 8-bit, for running in a browser
pip install -e ".[onnx]"
python scripts/export_autocomplete_onnx.py
```

All three take `--tokenizer`, and `--model-dir` or `--checkpoint`, for a model
that is not in the default place.

## Limits

- Rungs up to 200M have been built and trained for a few steps on a CPU. The
  larger rungs are parameter arithmetic and have never been instantiated.
- Everything was developed and measured on a CPU. Mixed precision,
  `torch.compile`, Apple MPS and multi-GPU training are implemented but have
  not been run with this version. Neither has the full-size run.
- Training above roughly 5B parameters needs sharded training (FSDP or
  similar), which is not implemented.
- Checkpoints carry an architecture version. Anything saved before version 2,
  which fixed the rotary embeddings and the initialisation, is refused on load.
- The autocomplete server is a local test tool: no authentication, one user.

## Layout

```
language_model/         the package
  config.py             Config, the scale ladder, parameter counts
  model/                the transformer
  training/             the trainer and the Muon optimizer
  data/                 memory-mapped token files
  tokenizer_hf.py       the tokenizer wrapper
scripts/                data, tokenizer, training, evaluation, serving, export
ui/autocomplete.html    the browser UI
demo/                   the recording above, as a GIF and as a video
tests/
```

Data, tokenizers, checkpoints and exports are written under the repository root
and ignored by git.

## Development

```bash
pip install -e ".[dev,onnx]"
ruff check . && ruff format --check .
mypy
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE)
