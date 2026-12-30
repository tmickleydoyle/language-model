# language-model

**[tmd1-2b for Ollama](releases/tmd1-2b/README.md)** drafts short Python scripts
for sums, averages, medians, minimums, maximums and counts on JSON lists.
It can request a statistics operation from an application, but plain chat is
not a reliable calculator. The model card includes download instructions,
a tested example and evaluation results. Weights are not stored in Git.

The [v1.1 training recipe](releases/tmd1-2b-v1.1/README.md) targets complete
Python command-line reports with a 4,096-token context. It is not a released
checkpoint.

A decoder-only transformer in PyTorch with one block design from 2 million to
2 trillion parameters, a training loop that resumes where it stopped, and a
prompt autocomplete that learns from what you send it.

![The autocomplete suggests "f the" for "The capital o". After the prompt "what is the capital of Ohio?" is sent, the same typing gets "f Ohio".](docs/autocomplete-learning.gif)

Everything below trains from scratch, on a laptop if that is what you have.
To try the model in the recording without training it, take its weights from
the [latest release](https://github.com/tmickleydoyle/language-model/releases/latest):

```bash
mkdir -p release && cd release
curl -LO https://github.com/tmickleydoyle/language-model/releases/latest/download/autocomplete-general-2.8M.pth
curl -LO https://github.com/tmickleydoyle/language-model/releases/latest/download/tokenizer.json
cd ..
python scripts/serve_autocomplete.py --checkpoint release/autocomplete-general-2.8M.pth \
    --tokenizer release
```

**Contents:** [Train a model](#train-a-model-on-hugging-face-data) ·
[A code model](#a-code-model) · [How it works](#how-it-works) · [Measured](#measured) ·
[Evaluation and export](#evaluation-and-export) · [Limits](#limits) ·
[Layout](#layout) · [Development](#development)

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
python scripts/train_autocomplete.py --scale 2M --device cpu --max-steps 2000 \
    --grad-accum-steps 1 --muon-lr 2e-3 --adamw-lr 1e-3 --eval-interval 500

# 5. Type to it at http://127.0.0.1:8765
python scripts/serve_autocomplete.py
```

![Five steps: download, tokenizer, encode, train, serve, and the files each one writes](docs/pipeline.svg)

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
step 500 | val loss 2.9588 (ppl 19.28) | smoothed 3.4271
step 1,000 | val loss 2.6258 (ppl 13.82) | smoothed 3.1188
step 1,500 | val loss 2.4794 (ppl 11.93) | smoothed 2.9784
step 2,000 | val loss 2.4165 (ppl 11.21) | smoothed 2.9209
```

"smoothed" is the same loss with the label smoothing that training uses; the
first number is the one to compare between runs.

In step 5, typing "Once upon a time, there was a little" gets
" girl named Lily. She loved to play" in gray. Tab accepts it.

In step 4, `--scale 2M` picks the smallest model and the other flags are a
recipe for a short run: 2,000 updates of 16 sequences, higher learning rates
than the defaults, validation every 500 steps. `--device cpu` is there because
that is what the numbers here were measured on; leave it out to use a GPU. If the run is interrupted, run
the same command again: it continues from `latest_checkpoint.pth`, which is
written every 500 steps.

### Train on something else

**Another Hugging Face dataset.** Name the dataset, the column that holds the
text and, if the dataset has several configurations, which one. A new dataset
means a new tokenizer and a new model, so give them their own directories:

```bash
python scripts/download_hf_dataset.py wikimedia/wikipedia --config 20231101.simple \
    --column text --rows 50000 --output-dir data/wiki
python scripts/train_autocomplete_tokenizer.py --data-dir data/wiki \
    --output-dir models/tokenizer_wiki
python scripts/pretokenize_autocomplete.py --data-dir data/wiki \
    --output-dir data/tokenized_wiki --tokenizer models/tokenizer_wiki
python scripts/train_autocomplete.py --scale 2M --device cpu --max-steps 2000 \
    --grad-accum-steps 1 --muon-lr 2e-3 --adamw-lr 1e-3 --eval-interval 500 \
    --data-dir data/tokenized_wiki --output-dir wiki_model --tokenizer models/tokenizer_wiki
python scripts/serve_autocomplete.py --checkpoint wiki_model/best_model.pth \
    --tokenizer models/tokenizer_wiki
```

**Your own text.** Skip the download and write `train.jsonl` and `val.jsonl`
yourself, one JSON object per line: `{"text": "..."}`.

**What stops you mixing things up.** A model only works with the tokenizer its
data was encoded with, and two tokenizers of the same size are
indistinguishable by shape. So the tokenizer step refuses to replace an
existing tokenizer, token files and checkpoints record which tokenizer made
them and every script refuses a different one, and a training run is not
resumed on data of another size than the data it started on.

### Train something bigger

`--scale` picks the model: `2M`, `20M`, `200M` and up (see the
[scale ladder](#7-scale-ladder)). Leave it out for the 19M autocomplete preset.
A bigger model wants more data and more steps, in directories of its own:
raise `--rows` and `--max-steps`, and for runs of tens of thousands of steps leave out the two
learning-rate flags to use the defaults (`2e-4` and `3e-5`).

Without `--device`, the script trains on a GPU when it finds one (CUDA, then
Apple MPS) and on the CPU otherwise. The numbers in this README were measured
on a CPU, and the GPU paths have not been run with this version (see
[Limits](#limits)).

| Flag | Effect |
|------|--------|
| `--scale 2M` ... `2T` | The model: a rung of the scale ladder |
| `--max-steps N` | Number of updates |
| `--batch-size N`, `--grad-accum-steps N` | Sequences per batch, and batches per update; a sequence is as long as the model's context |
| `--muon-lr`, `--adamw-lr` | Learning rates for the weight matrices and for embeddings and norms |
| `--precision auto\|fp32\|bf16\|fp16` | Mixed precision; `auto` picks 16-bit on CUDA (bf16 where supported) and fp32 elsewhere |
| `--no-chunked-loss` | Hold the logits of the whole batch: a few percent faster, more memory |
| `--gradient-checkpointing` | Recompute block activations in backward: far less memory, slower steps |
| `--block-size N` | Context length in tokens, instead of the model's own |
| `--no-qk-norm` | Leave out QK-norm: the model is then a Llama and can be exported to llama.cpp |
| `--max-memory-fraction F` | On a CPU or Apple GPU, refuse a run estimated to need more than this share of the machine's memory (0.6; 0 turns the check off) |
| `--max-attention-score S` | Without QK-norm, scale a head's queries and keys back when its largest attention score passes this (100; 0 turns it off) |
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

The recording at the top ([video](docs/autocomplete-learning.mp4)) shows the
same 2.8M-parameter model trained on prompts people type to coding assistants,
about 130K of them drawn from six Hugging Face datasets:

```bash
python scripts/download_small_data.py
python scripts/train_autocomplete_tokenizer.py --data-dir data/autocomplete_small \
    --output-dir models/tokenizer_small
python scripts/pretokenize_autocomplete.py --data-dir data/autocomplete_small \
    --output-dir data/tokenized_autocomplete_small --tokenizer models/tokenizer_small
python scripts/train_autocomplete.py --scale 2M --device cpu \
    --tokenizer models/tokenizer_small \
    --data-dir data/tokenized_autocomplete_small --output-dir autocomplete_model_small \
    --max-steps 4500 --grad-accum-steps 1 --muon-lr 2e-3 --adamw-lr 1e-3 \
    --warmup-ratio 0.03 --label-smoothing 0 \
    --eval-interval 500 --eval-batches 25 --checkpoint-interval 250
python scripts/serve_autocomplete.py --checkpoint autocomplete_model_small/best_model.pth \
    --tokenizer models/tokenizer_small
```

Training took 37 minutes on an Apple-silicon laptop CPU and reached a
validation loss of 2.42. That run used a tokenizer trained before this
recipe, so expect slightly different numbers. To make it finish everyday English as well, continue
it on Simple English Wikipedia, SQuAD questions and Alpaca instructions:

```bash
python scripts/download_english_data.py --prompts-dir data/autocomplete_small
python scripts/pretokenize_autocomplete.py --data-dir data/autocomplete_general \
    --output-dir data/tokenized_autocomplete_general --tokenizer models/tokenizer_small
python scripts/train_autocomplete.py --scale 2M --device cpu \
    --tokenizer models/tokenizer_small \
    --init-from autocomplete_model_small/best_model.pth \
    --data-dir data/tokenized_autocomplete_general --output-dir autocomplete_model_general \
    --max-steps 4500 --grad-accum-steps 1 --muon-lr 2e-3 --adamw-lr 1e-3 \
    --warmup-ratio 0.03 --label-smoothing 0 \
    --eval-interval 500 --eval-batches 25 --checkpoint-interval 250
python scripts/serve_autocomplete.py --checkpoint autocomplete_model_general/best_model.pth \
    --tokenizer models/tokenizer_small
```

## A code model

The same model can be trained as a coding assistant: it completes code, fills
in at a cursor, and reads a whole file to say what has to change in it. Trained
with `--no-qk-norm` it is a Llama, weight for weight, so it does not have to
stay in this repository: `scripts/export_llama.py` writes it as a Hugging Face
model and as a GGUF file, and llama.cpp runs that quantised on a laptop and
serves it to an editor.

Six commands train a small one on 5,868 TypeScript commits and export it:

```bash
pip install -e ".[data,llama]"

# 1. Files and the commits that changed them
python scripts/download_code_data.py

# 2. A vocabulary with the code model's special tokens
python scripts/train_autocomplete_tokenizer.py --data-dir data/code \
    --output-dir models/tokenizer_code --vocab-size 4000 --code-tokens

# 3. Encode them as files, fill-in-the-middle samples and edits
python scripts/pretokenize_code.py

# 4. Train a 1.3M-parameter Llama
python scripts/train_autocomplete.py --scale 2M --no-qk-norm --block-size 1024 \
    --tokenizer models/tokenizer_code --data-dir data/tokenized_code \
    --output-dir code_model --device cpu --max-steps 3000 --batch-size 8 \
    --grad-accum-steps 1 --muon-lr 2e-3 --adamw-lr 1e-3 --warmup-ratio 0.03 \
    --label-smoothing 0 --eval-interval 250 --eval-batches 20

# 5. Score it on held-out commits, and try it on a file of your own
python scripts/eval_code.py
python scripts/complete_code.py infill src/app.ts --line 12 --min-confidence 0

# 6. Write it for transformers and llama.cpp
python scripts/export_llama.py --gguf
```

Step 4 takes about 20 minutes on an Apple-silicon laptop CPU and ends at a
validation loss of 2.34. Step 5 prints what that buys:

```
kind      cases   tokens    loss  calibration   exact   shown   right
files       200    63527   2.793        0.025       -       -       -
infill      200     1356   4.069        0.045    5.5%    0.0%    0.0%
edit        184    35656   1.550        0.044    0.0%   94.0%   80.9%
```

"loss" is on the part the model has to write: every token of a file, the
missing piece at a cursor, the answer to an edit request. "exact" is how often
what it writes by itself is right. A completion is only worth showing where
the model is sure, so each one is also cut before the first token the model
gives less than 50%: "shown" is how often anything is left, "right" how often
what is left is correct. A model this small has learned the formats, not how
to program. It gets the rest of a line right one time in twenty and is sure
of none of them, which is why the command above passes `--min-confidence 0`.
It starts nearly every edit with something it is sure of, four times in five
rightly, and no edit comes out right.

[docs/code-model.md](docs/code-model.md) has the rest: the three kinds of
sample, the commands for a GPU, using the result from transformers and
llama.cpp, and what a day of small experiments says about preparing the data,
the model and the training before any of it is done at size.

## How it works

A language model does one thing: given the text so far, it gives every possible
next piece of text a probability. Training shows it real text and adjusts its
weights so that the piece that really came next gets more probability.
Generating is running it in a loop: pick a next piece, append it, ask again.
The rest of this section is how this repository does those two things, in the
order the data flows.

### 1. Text becomes numbers

**Tokens.** The model does not see characters or words but tokens: pieces of
text from a fixed vocabulary. `scripts/train_autocomplete_tokenizer.py` learns
that vocabulary from your data with byte-level BPE. It starts from the 256
possible bytes and keeps merging the pair of pieces that occurs most often into
a new piece, until there are 16,000. Common words end up as one token, rare
words as several, and because every byte has a token, any text at all can be
encoded. A word usually carries
the space before it (`" capital"` is one token), which matters for the
autocomplete later.

**Special tokens.** Four ids are reserved: `<pad>` 0, `<unk>` 1, `<bos>` 2 and
`<eos>` 3. Every text is stored as `<bos>`, its tokens, `<eos>`, cut off at
2,046 tokens, so the model learns where a text starts and where it should stop.

**Token files.** `scripts/pretokenize_autocomplete.py` writes all texts end to
end into one flat file of two-byte integers, `train.bin`, and a second one for
validation. Training reads them through a memory map, so the size of the corpus
costs disk, not memory.

**Training examples.** One example is a window of consecutive tokens at a
random place in that file, one context long (512 tokens for the small models).
The input is the window; the target is the same window shifted by one token.
Every position is therefore a prediction task of its own, 512 of them per
window, all computed in one pass.

### 2. The model

![The model: embedding, a stack of identical blocks, a final norm and an output projection tied to the embedding. One block is attention then feed-forward, each added back to the stream.](docs/architecture.svg)

**The stream.** Each token id selects a row of the embedding table: a vector of
`n_embd` numbers. That vector is the token's entry in the *residual stream*.
Nothing ever replaces it. Every layer reads the stream and adds something to
it, which is what the "add" circles in the picture are.

**Blocks.** The model is `n_layer` copies of one block. A block does two
things. *Attention* lets each token collect information from the tokens before
it; it is the only place where tokens interact. The *feed-forward* layer then
works on each token on its own. Both normalise what they read first (pre-norm)
and add their result back.

**Normalisation.** RMSNorm divides a vector by its root mean square and
multiplies each feature by a learned gain:

```
y = x / sqrt(mean(x²) + 1e-6) × gain
```

It is always computed in 32-bit floats, because the mean of squares overflows
in half precision.

**Output.** After the last block and one more RMSNorm, the output projection
turns each token's vector into one score per vocabulary entry, and a softmax
turns the scores into probabilities for the next token. That projection is the
embedding table itself, used in the other direction ("tied" weights), so a
token has one representation whether it is read or predicted. In the 2.8M
model the table is 2.0M of the 2.8M parameters.

There are no bias terms anywhere and no table of positions. Position is handled
inside attention.

### 3. Attention

![Grouped-query attention: three projections; queries and keys normalised and rotated by position; each key/value head shared by a group of query heads; causal attention; output projection.](docs/attention.svg)

For every token, attention answers: which earlier tokens matter here, and what
should be taken from them?

1. **Three projections.** From each token's vector the layer computes a *query*
   (what this token is looking for), a *key* (what it offers to others) and a
   *value* (what others receive if they attend to it).
2. **Heads.** The three are split into heads of `n_embd / n_head` features.
   Each head attends on its own, so different heads can track different things.
3. **Grouped queries.** There are fewer key and value heads than query heads
   (`n_kv_head`, a quarter of `n_head` by default), and each one serves a group
   of query heads. That shrinks the key and value projections, and the memory
   generation needs, by `n_head / n_kv_head`.
4. **QK-norm.** Queries and keys are each passed through an RMSNorm before they
   are compared. The attention score is a dot product, and without this its
   size would follow the size of the weights, which drifts during training.
   It is the one step a Llama does not have. `--no-qk-norm` leaves it out, and
   the weights then run in llama.cpp, Ollama and MLX as they are (see
   [A code model](#a-code-model)).
5. **Rotary positions (RoPE).** This is where order enters. The features of a
   query or key are taken in pairs (feature `i` with feature `i + head_dim/2`),
   and each pair is rotated by an angle that grows with the token's position:
   `position × 10000^(-2i/head_dim)`. When a query at position `m` meets a key at
   position `n`, the rotations cancel except for `m - n`, so the score depends
   on how far apart the two tokens are, not on where they sit. The sines and
   cosines are computed once and shared by every layer; there is nothing to
   learn.
6. **Causality.** A token may attend to itself and to earlier tokens, never to
   later ones. That is what lets one pass train every position at once, and
   what makes generation consistent with training.
7. **Mixing.** For each query head the scores over the allowed tokens go
   through a softmax, and the result weights the values:
   `softmax(q·k / sqrt(head_dim)) · v`. This runs in PyTorch's
   `scaled_dot_product_attention`.
8. **Back to the stream.** The heads are joined, projected by `o_proj`, and
   added to the residual stream.

**The cache.** When generating, the keys and values of earlier tokens never
change, because nothing later can influence them. They are kept per layer (for
the key/value heads only, which is where grouped queries pay off), and a new
token computes just its own. Once the text outgrows the context the window has
to slide, every position shifts, and generation falls back to recomputing the
last context each step.

### 4. Feed-forward

![Left: SwiGLU, two projections of which one gates the other, then a projection back. Right: a router sends each token to a few of many SwiGLU experts.](docs/feedforward.svg)

**SwiGLU.** The feed-forward layer is `down(silu(gate(x)) × up(x))`: two
projections up to a wider space, one of them squashed by SiLU and used to gate
the other, and a projection back. The wider space is `ffn_dim`, 8/3 of
`n_embd` rounded up to a multiple of 64.

**Mixture of experts.** The 200B and 2T rungs replace that one layer with many
of them ("experts") and a router. The router scores every expert for every
token; the token goes through the top few, and their outputs are averaged with
the router's probabilities, rescaled to sum to one. Total parameters grow with
the number of experts while the work per token grows only with how many are
used. A small extra loss keeps the router from sending everything to the same
experts:

```
balance = num_experts × Σ over experts (its share of all routing choices × its mean router probability)
```

It equals 1 when routing is even, and is added to the training loss with a
weight of 0.01.

### 5. Starting values

Before training, weights are drawn from a normal distribution with standard
deviation `min(0.02, 1/sqrt(inputs))`. The second term only matters for layers
wider than 2,500, where it keeps the output from growing with the width. The
two projections that write into the residual stream (`o_proj` and `down_proj`)
are scaled down further, by `sqrt(2 × n_layer)`, so that adding two things per
block does not make the stream grow with depth. Gains start at 1.

### 6. The loss

The model is scored with cross-entropy: minus the log of the probability it
gave to the token that really came next, averaged over every position in the
batch. A model that knows nothing scores `ln(16000) = 9.68`. The TinyStories
model above reaches 2.42, which is as uncertain as choosing among
`e^2.42 ≈ 11.2` equally likely tokens; that number is the perplexity.

The scores for one batch are the largest thing training holds: batch × context
× vocabulary numbers, 524 MB for 16 × 512 × 16,000, and growing with both
vocabulary and context. So the loss is computed over 2^25 scores at a time, and
each such chunk is thrown away after the forward pass and recomputed when
gradients flow back through it. Memory peaks at one chunk instead of the whole
batch, and the price is running the output projection twice (4% slower; see
[Measured](#measured)). `--no-chunked-loss` turns it off.

With a mixture of experts, the balance loss of every layer is added. The
training script smooths the labels by 0.05 unless told otherwise
(`--label-smoothing`): the target is 95% the real token and 5% spread over the
vocabulary, which discourages overconfidence. Validation reports the plain
cross-entropy and, as "smoothed", the same thing the training loss measures.

### 7. Scale ladder

![Parameters per rung on a logarithmic axis, from 1.8M to 1.99T. For the two largest rungs most parameters are experts a token is not routed to.](docs/scale-ladder.svg)

The same block is used at every size. `Config.scale_preset(name)` returns the
numbers for one rung:

| Rung | Width | Layers | Heads (q/kv) | Context | Feed-forward | Parameters |
|------|-------|--------|--------------|---------|--------------|------------|
| 2M   | 128   | 4      | 4 / 1        | 512     | dense        | 1.8M  |
| 20M  | 384   | 9      | 6 / 2        | 512     | dense        | 20.3M |
| 200M | 1024  | 16     | 16 / 4       | 2048    | dense        | 210M  |
| 2B   | 2304  | 32     | 36 / 9       | 4096    | dense        | 1.93B |
| 7B   | 4096  | 38     | 32 / 8       | 8192    | dense        | 6.97B |
| 20B  | 5120  | 70     | 40 / 10      | 8192    | dense        | 20.0B |
| 200B | 6144  | 64     | 48 / 12      | 16384   | 32 experts, 2 active  | 200B (18.9B active) |
| 2T   | 8192  | 96     | 64 / 16      | 32768   | 128 experts, 8 active | 1.99T (141B active) |

The count follows directly from the shapes
(`Config.parameter_count()` computes it without building the model):

```
embedding   = vocab_size × n_embd                               (also the output projection)
attention   = 2 × n_embd² + 2 × n_embd × n_kv_head × head_dim   (q, o and k, v)
              + 2 × head_dim                                    (the two QK-norm gains, if any)
feedforward = 3 × n_embd × ffn_dim                              (× num_experts, plus a router, with experts)
norms       = 2 × n_embd per block, n_embd at the end
total       = embedding + n_layer × (attention + feedforward + norms) + n_embd
```

The table assumes each rung's own vocabulary. The training script replaces it
with the tokenizer's, which is why the 2M rung has 2.8M parameters with a
16,000-token vocabulary: 2,048,000 in the embedding, 188,736 in each of the 4
blocks, 128 in the final norm.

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

### 8. Training

![One training step: windows of tokens from disk, the model's predictions, the loss, gradients, clipping, two optimizers, and the learning-rate schedule.](docs/training.svg)

`language_model/training/lm_trainer.py` repeats one step `max_steps` times:

1. **Read.** Take `batch_size` random windows from `train.bin`.
2. **Predict and score.** Run the model and compute the loss. On a CUDA GPU
   this runs in 16-bit floats (`--precision`); norms and the loss stay in
   32-bit.
3. **Gradients.** Back-propagate. With `--grad-accum-steps N` steps 1 to 3 run
   `N` times and the gradients add up, which gives a larger batch without the
   memory for it.
4. **Clip.** If the gradient's overall length exceeds 1, scale it down to 1.
5. **Update**, with two optimizers:
   - **Muon** for every weight matrix in attention and feed-forward. It keeps
     a momentum of the gradient (0.95, Nesterov) and then replaces that matrix
     by, approximately, the nearest one whose singular values are all 1, using
     five rounds of Newton-Schulz iteration. The update then has the same strength in every
     direction instead of being dominated by a few. It is multiplied by the
     learning rate and `sqrt(max(rows, columns))`. Matrices of the same shape
     are orthogonalised together in one batched call.
     Its step has the same size whatever the gradient. In a model without
     QK-norm that makes the attention scores grow step after step, and past
     some size training breaks down
     ([measured](docs/code-model.md#training)). So after every update the
     trainer scales back the queries and keys of any head whose largest score
     is over 100, and logs the largest score.
   - **AdamW** for the embedding table and the norm gains, which are not
     matrices acting on the stream in the same way: betas 0.9 and 0.95, weight
     decay 0.01.
6. **Learning rate.** Both rates rise linearly over the first 5% of the run
   and then follow a cosine down to 10% of their peak.

**Validation.** Every `--eval-interval` steps the model is scored on held-out
windows. They are the same windows every time, so two numbers from the same
run are comparable. The best model so far is saved as `best_model.pth`, and
training stops early after five evaluations without improvement. A few
completions of validation texts are logged along the way.

**Checkpoints and resuming.** Every `--checkpoint-interval` steps
`latest_checkpoint.pth` is written to a temporary file and renamed, so a crash
cannot leave half a file. It holds the weights, both optimizers' state, the
step, the history and the state of the random generator that picks windows. A
resumed single-process run therefore sees exactly the batches it would have
seen. Checkpoints
record the model's shape and an architecture version: a checkpoint of another
shape in the same directory is not resumed from, a `best_model.pth` of another
shape is renamed instead of overwritten, and weights from an older version of
the architecture are refused. A checkpoint holds tensors and plain values only
and is loaded as such, so a checkpoint file cannot run code.

**Memory.** `--gradient-checkpointing` stores no activations inside the blocks
and recomputes them during back-propagation: far less memory, slower steps.
Together with the chunked loss it took a 16 × 512 batch from 4.84 GiB to
1.43 GiB. On a CPU or an Apple GPU a run that is out of memory does not stop:
it swaps, and the machine with it. So before it builds the model the trainer
estimates what a step will hold (the weights, their gradients and optimizer
state, about 115 bytes of activations per token, block and unit of width, and
the logits) and refuses a run that needs more than 60% of the machine's
memory.

**Several GPUs.** Under `torchrun` each process draws its own windows and
gradients are averaged with `DistributedDataParallel`; the first process
evaluates and writes checkpoints.

### 9. Generating

`model.generate` runs the loop from the top of this section. Each step takes
the scores for the next token and:

- divides them by `temperature` (below 1 favours the likely tokens, 0 in the
  server means always the most likely one),
- optionally keeps only the `top_k` highest, or the smallest set whose
  probabilities add up to `top_p`,
- samples one token from what is left and appends it.

It stops after `max_new_tokens`, or earlier at `<eos>` when the caller passes
`eos_token_id`, as the server does. A
`logits_processor` can edit the scores before sampling; the autocomplete uses
that hook.

### 10. The autocomplete

![While you type: split at the last space, spell out what was typed, continue while confident. When you send: retrain a working copy on the three most recent prompts, held close to the original.](docs/autocomplete.svg)

`scripts/serve_autocomplete.py` serves `ui/autocomplete.html` with the
standard library only.

**Finishing what you typed.** If the text ends in the middle of a word, as in
"The capital o", its tokens are ones the model never saw in training, where
`" of"` is a single token. So the model reads only up to the last space, and
its first tokens are restricted to ones that spell out what was typed after it.
" o" can become " of" or " on", never " the".

**Only when confident.** The page asks for the most likely token at each step
and for the suggestion to stop before the first one with less than 50%
probability (adjustable under Settings). A half-finished word is trimmed back to the last whole one.
An unsure model suggests one word, or nothing, rather than a guess.

**Learning from what you send.** Enter sends the prompt, and the model learns
from it:

- A *working copy* of the model is set back to the trained weights. It always
  starts from there, so nothing accumulates, a prompt stops having any effect
  once it is no longer among the three most recent, and "Forget all" is simply
  that reset.
- The copy is trained on the three most recent prompts for at most 30 steps
  (AdamW, learning rate 0.001), which takes about a second on a CPU.
- Training on three sentences pulls the whole model towards them. Two things
  hold it back. Training stops as soon as the loss on the prompts is 0.5 or
  lower. And every step also minimises *drift*: when the server starts, the
  trained model writes 16 short passages of its own and records what it
  predicts at each token; the copy is penalised (KL divergence, weight 4) for
  predicting anything else there.

After "what is the capital of Ohio?", typing "The capital o" suggests "f Ohio",
and so does asking in different words. It is the model's own prediction, not a
lookup of earlier prompts. Suggestions that come from what it learned are
marked "Personal"; "Learn from these" switches between the copy and the trained
model.

The cost, measured on held-out prompts with the 2.8M model: one learned prompt
raises the loss elsewhere by about 0.05. Learning eight at once raised it by
about 0.2, which is why the window is three. Without the two guards, 32
training steps raise it by 0.63.

Sent prompts are stored in plain text in `data/sent_prompts.jsonl`.

## Measured

All on a laptop CPU.

| | |
|---|---|
| 2.8M model, TinyStories, 2,000 updates of 16 x 512 tokens | validation loss 2.42 in about 20 minutes |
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

For a model that is not in the default place, all three take `--tokenizer`,
the first two `--model-dir` (and the first `--data-dir`), and the export
`--checkpoint`.

A code model has its own two: `scripts/eval_code.py` and
`scripts/export_llama.py` (see [A code model](#a-code-model)).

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
- The code model has been trained at 1.3M to 6.3M parameters, on a laptop CPU.
  The GPU commands in [docs/code-model.md](docs/code-model.md) have not been
  run, and the 7B rung cannot be trained with this code: its weights,
  gradients and optimizer state are 98 GB before any activations.

## Layout

```
language_model/         the package
  config.py             Config, the scale ladder, parameter counts
  model/                the transformer
  training/             the trainer and the Muon optimizer
  data/                 memory-mapped token files, the samples of a code model
  tokenizer_hf.py       the tokenizer wrapper
scripts/                data, tokenizer, training, evaluation, serving, export
ui/autocomplete.html    the browser UI
docs/                   the pictures in this README and the recording
tests/
```

Data, tokenizers, checkpoints and exports are written under the repository root
and ignored by git.

## Development

```bash
pip install -e ".[dev,onnx,llama]"
ruff check . && ruff format --check .
mypy
pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE)
