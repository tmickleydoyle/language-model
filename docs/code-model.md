# A code model

The same model, trained to be a coding assistant. It completes code, fills in
at a cursor, and reads a whole file to say what has to change in it. This page
goes from nothing to a model that runs in an editor on a laptop:

[Run it small on a laptop](#run-it-small-on-a-laptop) ·
[What it is trained on](#what-it-is-trained-on) ·
[Train it on a GPU](#train-it-on-a-gpu) ·
[Use it from transformers and llama.cpp](#use-it-from-transformers-and-llamacpp) ·
[What the small experiments showed](#what-the-small-experiments-showed) ·
[Limits](#limits)

## Run it small on a laptop

```bash
pip install -e ".[data,llama]"

# 1. Files and the commits that changed them: 5,868 TypeScript commits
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
python scripts/complete_code.py edit src/app.ts --request "Rename load to fetchItem"

# 6. Write it for transformers and llama.cpp
python scripts/export_llama.py --gguf
```

| Step | Reads | Writes |
|------|-------|--------|
| 1 | `bigcode/commitpackft` on the Hub | `data/code/train.jsonl`, `val.jsonl` |
| 2 | `data/code/` | `models/tokenizer_code/tokenizer.json` |
| 3 | the text and the tokenizer | `data/tokenized_code/train.bin`, `train.idx`, `val.bin`, `val.idx`, `meta.json` |
| 4 | the token files | `code_model/best_model.pth`, `latest_checkpoint.pth`, `metrics.json`, `training.log` |
| 5 | `code_model/best_model.pth`, `data/code/val.jsonl` | nothing |
| 6 | `code_model/best_model.pth` | `code_model/llama/`: a Hugging Face model and `model.gguf` |

Step 4 takes about 20 minutes on an Apple-silicon laptop CPU and ends at a
validation loss of 2.34. Step 5 prints what that buys:

```
kind      cases   tokens    loss  calibration   exact   shown   right
files       200    63527   2.793        0.025       -       -       -
infill      200     1356   4.069        0.045    5.5%    0.0%    0.0%
edit        184    35656   1.550        0.044    0.0%   94.0%   80.9%
```

- **loss** is on the part the model has to write: every token of a file, the
  missing piece at a cursor, the answer to an edit request. It is the number
  to compare between two models or two ways of preparing the data.
- **exact** is how often what the model writes by itself is right: the rest
  of a line, or blocks that turn the old file into the new one.
- **shown** and **right** are about confidence. A completion is only worth
  showing where the model is sure, so each one is cut before the first token
  the model gives less than 50%. "shown" is how often anything is left, and
  "right" how often what is left is how the expected text starts.
- **calibration** is the gap between how sure the model says it is of the
  next token and how often it is right, averaged over all tokens (0 is
  perfect). If it is small, a threshold on confidence means what it says.

A model this small has learned the formats, not how to program. It gets the
rest of a line right one time in twenty and is sure of none of them, so
`complete_code.py infill` prints nothing unless `--min-confidence 0` is
passed. It starts nearly every edit with something it is sure of, four
times in five rightly, and no edit comes out right.

Everything these commands write is ignored by git and can be deleted when you
are done: `data/code`, `data/tokenized_code`, `models/tokenizer_code` and
`code_model`.

**Your own repositories.** `--local-dir` reads the source files of every
repository in a directory, and keeps each repository's files together, so the
model sees how an application is laid out:

```bash
python scripts/download_code_data.py --rows 0 --local-dir ~/code
```

It can be combined with a dataset: leave out `--rows 0`.

## What it is trained on

A base model can only do what its training data showed it. So the three things
a coding assistant is asked for are three kinds of sample, and
`scripts/pretokenize_code.py` turns every file and commit into them
(`language_model/data/code_samples.py` has the code).

**Files.** The files of one repository, one after another, each under its
path. This is plain next-token prediction and is where the model learns to
write code:

```
<|repo_name|>me/shop
<|file_sep|>package.json
{ "name": "shop", ...
<|file_sep|>src/cart.ts
export function total(items: Item[]) { ...<eos>
```

**Fill-in-the-middle.** A file cut at a cursor. The model reads what is before
and after the cursor and writes what belongs in between, which is what an
editor asks for on every keystroke:

```
<|repo_name|>me/shop
<|file_sep|>src/cart.ts
<|fim_prefix|>export function total(items: Item[]) {
  return <|fim_suffix|>
}
<|fim_middle|>items.reduce((sum, item) => sum + item.price, 0)<eos>
```

The cursor is placed where an editor would ask. In 40% of the cuts the missing
piece is the rest of a line. In another 40% it is the rest of a line and the
lines nested under it, up to the line that closes them. The other 20% are any
span of characters. A file longer than one sample is cut once in every stretch
a sample has room for, so all of it is used. Half of the samples leave out
the two header lines, because llama.cpp leaves them out unless the context
has room to spare.

**Edits.** A file and a change to make to it, both taken from a commit: the
file before the commit, the commit's subject line as the request, and the
change as search/replace blocks, the format coding assistants exchange. It is
written as a chat turn:

```
<|im_start|>user
Use numeric ids
<|file_sep|>src/load.ts
export function load(id: string) { ...<|im_end|>
<|im_start|>assistant
src/load.ts
<<<<<<< SEARCH
export function load(id: string) {
=======
export function load(id: number) {
>>>>>>> REPLACE
<|im_end|><eos>
```

Each search text has as many unchanged lines around it as it takes to occur
exactly once in the file, and a commit is only used if its blocks, written
out, read back and applied, give exactly the file after the commit. Two
variants teach the model to scan a file rather than to follow an instruction.
In 30% of the commits that change more than one place, the first block is
given as already made and the model is asked to "update the rest of the file
to match". In 10% the file shown is the one after the commit, and the answer
is "No changes needed."

**Special tokens.** A tokenizer trained with `--code-tokens` has 28 more
special tokens after the usual four: the seven above, `<|fim_pad|>`,
`<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>` and 16
reserved ones. Their names are the ones llama.cpp looks for. The tool-call
tokens and the reserved ones are not used yet. They are there because a token
added later changes the size of the vocabulary, and every checkpoint with it.
Source text is encoded so that the name of a special token inside a file stays
text: a file that contains `<eos>` does not end the sequence.

**Where a training window starts.** Token files are read as random windows, and
for prose any token is a fine place to start one. A fill-in-the-middle prompt
or an edit request only makes sense from its first token, so the encoder also
writes an index (`train.idx`) of where a window may start: at the first token
of every sample, and every `--stride` tokens inside a repository's files.
`--max-tokens` is the longest fill-in-the-middle or edit sample. Train with a
context (`--block-size`) at least that long.

**A Llama.** `--no-qk-norm` leaves out the one step of the model a Llama does
not have (see the README, [Attention](../README.md#3-attention)). What is left
is a Llama weight for weight: `transformers` loads the exported directory as a
`LlamaForCausalLM` and computes the same logits, which a test checks. That is
what lets llama.cpp, Ollama and MLX run the model, quantise it, and serve it
to editors and coding harnesses.

## Train it on a GPU

Nothing here has been run on a GPU (see [Limits](#limits)). The commands are
the ones above with a larger model, more data and a longer context; run the
first one before trusting the second.

In a Colab notebook, keep data and checkpoints on Drive so that a new session
continues where the last one stopped:

```python
from google.colab import drive
drive.mount("/content/drive")
%cd /content
!git clone https://github.com/tmickleydoyle/language-model.git
%cd language-model
!pip install -e ".[data,llama]"
!nvidia-smi
```

**1. Check the GPU path.** Two minutes, the laptop recipe on the GPU:

```bash
python scripts/download_code_data.py
python scripts/train_autocomplete_tokenizer.py --data-dir data/code \
    --output-dir models/tokenizer_code --vocab-size 4000 --code-tokens
python scripts/pretokenize_code.py
python scripts/train_autocomplete.py --scale 2M --no-qk-norm --block-size 1024 \
    --tokenizer models/tokenizer_code --data-dir data/tokenized_code \
    --output-dir code_model --max-steps 200 --batch-size 8 --grad-accum-steps 1 \
    --muon-lr 2e-3 --adamw-lr 1e-3 --eval-interval 100
```

The log says which device and precision it chose, and how many tokens per
second it trains. Multiply by what the GPU costs to know what a run costs.

**2. A real run.** 300,000 TypeScript commits, a 32,000-token vocabulary, a
4,096-token context and the 200M rung:

```bash
DRIVE=/content/drive/MyDrive/code-model

python scripts/download_code_data.py --dataset bigcode/commitpack --rows 300000 \
    --licenses mit,apache-2.0,bsd-3-clause,bsd-2-clause,isc --output-dir $DRIVE/data
python scripts/train_autocomplete_tokenizer.py --data-dir $DRIVE/data \
    --output-dir $DRIVE/tokenizer --vocab-size 32000 --code-tokens
python scripts/pretokenize_code.py --data-dir $DRIVE/data --tokenizer $DRIVE/tokenizer \
    --output-dir $DRIVE/tokens --max-tokens 4096 --edit-rate 0.5
python scripts/train_autocomplete.py --scale 200M --no-qk-norm --block-size 4096 \
    --tokenizer $DRIVE/tokenizer --data-dir $DRIVE/tokens --output-dir $DRIVE/model \
    --batch-size 4 --grad-accum-steps 8 --max-steps 30000 --label-smoothing 0 \
    --eval-interval 1000 --checkpoint-interval 250
python scripts/eval_code.py --model-dir $DRIVE/model --data-dir $DRIVE/data \
    --tokenizer $DRIVE/tokenizer --device cuda
python scripts/export_llama.py --gguf --checkpoint $DRIVE/model/best_model.pth \
    --tokenizer $DRIVE/tokenizer
```

The learning rates are the script's defaults for long runs (2e-4 and 3e-5), a
tenth of the laptop recipe's. Nothing measured here says they are right for
this model: the first thing worth a GPU hour is 3,000 updates at two or three
rates.

Run the training command again after a disconnect: it continues from
`latest_checkpoint.pth`. If it runs out of memory, halve `--batch-size` and
double `--grad-accum-steps`, or add `--gradient-checkpointing`.

**What fits where.** Training holds the weights, their gradients and the
optimizer's state, about 14 bytes per parameter, before any activations. These
are computed from the shapes, not measured:

| Rung | Parameters | Weights, gradients, optimizer | Trains on |
|------|------------|-------------------------------|-----------|
| 20M  | 20.3M | 0.3 GB | anything |
| 200M | 210M  | 2.9 GB | one 16 GB GPU |
| 2B   | 1.93B | 27 GB  | one 40 GB GPU, with gradient checkpointing |
| 7B   | 6.97B | 98 GB  | several GPUs with the model sharded across them, which is not implemented |

So the 7B rung is in the ladder for what it is, not because one command
trains it. Between the 2B rung and it stand sharded training and a corpus an
order of magnitude larger than CommitPack's TypeScript (see
[Limits](#limits)).

## Use it from transformers and llama.cpp

`scripts/export_llama.py` writes `code_model/llama/`, which is a Hugging Face
model: the weights (`model.safetensors`), `config.json`, the tokenizer with
its chat template, `generation_config.json` and a model card (`README.md`)
that says what the model is and shows the three prompts. With `--gguf` it
also writes `model.gguf` for llama.cpp.

**transformers.** The directory loads like any other model, from disk or from
the Hub:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("code_model/llama")
model = AutoModelForCausalLM.from_pretrained("code_model/llama")

before, after = "export const limit = ", "\n"
prompt = f"<|fim_prefix|>{before}<|fim_suffix|>{after}<|fim_middle|>"
inputs = tokenizer(prompt, return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=32, do_sample=False)
new = output[0, inputs.input_ids.shape[1] :]
print(tokenizer.decode(new, skip_special_tokens=True))
```

```bash
huggingface-cli upload your-name/your-model code_model/llama
```

**llama.cpp.**

```bash
# 4 bits per weight
llama-quantize code_model/llama/model.gguf code_model/llama/model-q4.gguf Q4_K_M

# An OpenAI-compatible server with the model's fill-in-the-middle endpoint
llama-server -m code_model/llama/model-q4.gguf --port 8012
```

`llama-server` is then what an editor or a coding harness talks to:

- **Completion as you type.** `POST /infill` with `input_prefix` and
  `input_suffix` is what editor plugins for llama.cpp call. llama.cpp finds
  the fill-in-the-middle tokens by their names and builds the prompt the model
  was trained on. It keeps the keys and values of the part of the prompt that
  did not change, so a keystroke re-reads what follows the cursor and not the
  whole file.
- **Edits and chat.** `POST /v1/chat/completions`. The chat template in the
  file is the turn format of the edit samples: a user message of a request,
  then `<|file_sep|>`, the path, a line break and the file, gets
  search/replace blocks back.
- **Only when sure.** Both endpoints return the probability of every token
  when asked (`n_probs`). A client that wants confident suggestions cuts at
  the first token under its threshold, as `complete_code.py` does.

**Checked.** With the model above, on a CPU: llama.cpp splits text into the
same tokens as the tokenizer here, and plain completion, `/infill` and the
chat endpoint write the same text as this repository's own generation, token
for token. So does plain completion after quantising to 4 bits, and so does
transformers for all three prompts.

**On a 16 GB laptop.** A model's weights at 4 bits take a little over half a
byte per parameter: about 4.2 GB for the 7B rung, plus about 0.16 MB of keys
and values per token of context, 1.3 GB at 8,192 tokens. These are computed
from the shapes. Nothing larger than the model above has been exported or
run.

## What the small experiments showed

One day of small models on a laptop CPU, to settle how to prepare the data,
shape the model and train it before any of that is done at size.

Every run is a Llama of 1.8M parameters (128 wide, 4 layers, 4 query heads
over one key/value head, an 8,000-token vocabulary), trained for 1,000 updates
of 8 × 1,024 tokens. That is 8.2M tokens, a sixth of the 49.6M the data comes
to: 17,243 TypeScript commits, all of CommitPackFT and the first 12,000 rows
of CommitPack, encoded as described above. One thing is changed per run. All
runs are scored on the same 300 held-out records with the losses
`eval_code.py` reports: on a file, on the missing piece at a cursor, on the
answer to an edit request.

Three runs that differ only in their seed came out at 4.14 to 4.17 on files,
4.87 to 4.93 on fill-in-the-middle and 3.29 to 3.32 on edits. A difference
under about 0.05 therefore says nothing. The baseline below is their mean.

### Preparing the data

| Run | Files | Infill | Edit | Rest of a line right |
|-----|-------|--------|------|----------------------|
| Baseline (mean of three seeds) | 4.15 | 4.90 | 3.30 | 13% |
| No fill-in-the-middle samples | 4.13 | 6.49 | 3.31 | 0% |
| Every file cut for fill-in-the-middle | 4.15 | 4.77 | 3.28 | 14% |
| No edit samples | 4.13 | 4.83 | 4.95 | 13% |
| Windows start anywhere (two seeds) | 4.19 | 4.85 | 3.34 | 14% |
| Starts in files every 1,024 tokens, not 512 (two seeds) | 4.16 | 4.88 | 3.31 | 13% |
| Context of 2,048 tokens, 4 sequences a step | 4.28 | 5.09 | 3.39 | 12% |

- **Fill-in-the-middle has to be in the data, and it is free.** Without those
  samples the model cannot do it: 6.49, and not one line right. With every
  file cut for it, fill-in-the-middle improves again (4.77) and the loss on
  whole files does not move, because what is before the cursor is a file
  being written.
- **So are edits.** They are 7% of the tokens. Leaving them out moves nothing
  else by more than a seed does, and takes the loss on edits from 3.30 to
  4.95.
- **Where a window starts matters little.** Starting at samples rather than
  anywhere is a little better on files and edits (4.15 against 4.19, 3.30
  against 3.34) and a little worse on fill-in-the-middle (4.90 against 4.85).
  How close together the starts inside files are makes no difference.
- **A context longer than the task needs costs.** Trained on windows of 2,048
  tokens, four to a step, every loss is worse than the baseline's on the same
  cases. Trained on windows of 512, sixteen to a step, a model scores 3.96,
  4.72 and 3.02 on the cases that fit 512 tokens, where the baseline scores
  4.11, 4.90 and 3.04. The context length is not part of the weights, so a
  model can be trained on short windows first and continued on long ones
  (`--init-from` with a larger `--block-size`).
- **A larger vocabulary is better per byte.** With vocabularies of 4,000,
  8,000 and 16,000 tokens the loss on files is 1.80, 1.72 and 1.65 bits per
  byte after the same number of tokens. The larger vocabulary also means a
  larger embedding table and more text per token.

### What the corpus is like

Measured on 3,000 CommitPack TypeScript commits that are not in the training
data; the lengths on 1,200 of them, with the 8,000-token vocabulary.

| | |
|---|---|
| Left out by `download_code_data.py` | 1.7% are under 50 characters, 1.7% over 200,000, 0.4% have a line over 1,000 characters, 1.2% are exact copies |
| Not left out | 5.0% of files, 10% of bytes, are `.d.ts` declarations; 5.6% are tests; 0.1% say they are generated |
| Later versions of a file already seen | 2.3% of the first 1,000 commits, 9.0% of the first 11,441 (16% of bytes), and rising with every commit read. They are used for their change only. |
| Licenses | MIT 66%, Apache-2.0 20%, AGPL-3.0 6%, BSD-3-Clause 5%, MPL-2.0 1%, LGPL-2.1 1%. `--licenses` keeps the ones named. |
| Commit subjects | 5 words in the middle; 16% have fewer than 3 |
| Commits that become blocks | 96.5%. Of those, 51% change one place, 33% two or three, 16% four or more. The middle commit changes 3.7% of its file; 4.3% replace more than half of it. |
| File length | 1,872 tokens in the middle, 9,279 at the 90th percentile, 15,453 at the 95th. Half of all tokens are in files longer than 8,192. |
| Size | About 1.0M commits and 3.6B tokens of file content, counting every version, at 3.8 bytes per token (16,000-token vocabulary) |

How much fits a context:

| Context | Files that fit | Edit samples that fit |
|---------|----------------|-----------------------|
| 1,024   | 32% | 23% |
| 2,048   | 53% | 46% |
| 4,096   | 74% | 70% |
| 8,192   | 89% | 87% |
| 16,384  | 96% | 96% |

### The model

| Run | Parameters | Files | Infill | Edit |
|-----|------------|-------|--------|------|
| Baseline: 128 wide, 4 layers, 1 key/value head | 1.78M | 4.15 | 4.90 | 3.30 |
| 4 key/value heads | 1.88M | 4.09 | 4.89 | 3.25 |
| 96 wide, 8 layers | 1.54M | 4.18 | 5.02 | 3.33 |
| 192 wide, 2 layers | 2.31M | 4.10 | 4.83 | 3.27 |
| 256 wide, 6 layers | 6.28M | 3.95 | 4.82 | 3.13 |
| With QK-norm (two seeds) | 1.78M | 4.14 | 4.95 | 3.30 |
| 256 wide, 6 layers, with QK-norm | 6.28M | 3.74 | 4.63 | 2.94 |

- **Size works as it should.** 3.5 times the parameters is 0.20 better on
  files and 0.17 better on edits for the same tokens.
- **Sharing one key/value head costs a little at this size**: four of them are
  0.06 better on files and 0.05 on edits, for 5% more parameters. The larger
  rungs share one key/value head among four query heads, not among all.
- **Depth did not pay here.** The three shapes have about the same number of
  parameters in their blocks (their embedding tables differ with the width).
  The deepest is the worst.
- **QK-norm makes no difference at 1.8M parameters and a large one at 6.3M**
  (3.74 against 3.95 on files), at the same learning rates. The next section
  is why.

### Training

"The recipe's" learning rates are the ones in the laptop commands: 2e-3 for
Muon and 1e-3 for AdamW. The largest attention score is the largest score in
any block, before the softmax, on held-out text. After 1,000 updates:

| Optimizer | Learning rates | Files | Infill | Edit | Largest attention score |
|-----------|----------------|-------|--------|------|-------------------------|
| Muon | halved | 4.34 | 5.05 | 3.46 | 36 |
| Muon | the recipe's | 4.15 | 4.90 | 3.30 | 63 |
| Muon | doubled | 4.13 | 4.99 | 3.31 | 466 |
| Muon | times 4 | 4.60 | 6.14 | 3.73 | 2,094 |
| Muon, scores clipped at 100 | the recipe's | 4.17 | 4.93 | 3.32 | 68 |
| Muon, scores clipped at 100 | doubled | 4.05 | 4.92 | 3.24 | 85 |
| Muon, scores clipped at 100 | times 4 | 4.12 | 4.96 | 3.31 | 87 |
| Muon, but AdamW for queries and keys | the recipe's | 4.16 | 4.93 | 3.35 | 29 |
| Muon, but AdamW for queries and keys | doubled | 4.02 | 4.86 | 3.21 | 40 |
| Muon, but AdamW for queries and keys | times 4 | 3.90 | 4.96 | 3.11 | 67 |
| AdamW | 1e-3 | 4.20 | 5.02 | 3.41 | 23 |
| AdamW | 3e-3 | 3.97 | 4.93 | 3.19 | 33 |
| AdamW | 6e-3 | 4.01 | 5.14 | 3.24 | 57 |
| AdamW | 1e-2 | 4.54 | 5.83 | 3.72 | 382 |
| Muon, model with QK-norm | the recipe's | 4.14 | 4.95 | 3.30 | 9 |
| Muon, model with QK-norm | doubled | 3.97 | 4.85 | 3.16 | 13 |
| Muon, model with QK-norm | times 4 | 3.86 | 4.89 | 3.04 | 18 |
| Muon, model with QK-norm | times 8 | 3.81 | 4.89 | 3.01 | 25 |

The same with 6.3M parameters (256 wide, 6 layers):

| Optimizer | Learning rates | Files | Infill | Edit |
|-----------|----------------|-------|--------|------|
| Muon | the recipe's | 3.95 | 4.82 | 3.13 |
| Muon, but AdamW for queries and keys | doubled | 3.59 | 4.60 | 2.84 |
| Muon, but AdamW for queries and keys | times 4 | 3.51 | 4.50 | 2.79 |
| Muon, model with QK-norm | the recipe's | 3.74 | 4.63 | 2.94 |
| Muon, model with QK-norm | times 4 | 3.51 | 4.51 | 2.75 |

And after 3,000 updates. Between 1,000 and 3,000 these models learn to copy
from what they are reading, which an edit needs (its search text is lines of
the file) and everything else gains from, and the losses fall steeply:

| Optimizer | Learning rates | Validation loss after 1,000, 2,000, 3,000 updates | Files | Infill | Edit | Rest of a line right |
|-----------|----------------|------|-------|--------|------|------|
| Muon | the recipe's | 4.07, 3.16, 2.83 | 2.95 | 3.90 | 1.45 | 14% |
| Muon, scores clipped at 100 | times 4 | 4.25, 3.82, 3.50 | 3.46 | 4.40 | 2.60 | 12% |
| Muon, but AdamW for queries and keys | the recipe's | 4.08, 3.69, 3.56 | 3.51 | 4.48 | 2.76 | 12% |
| Muon, model with QK-norm | times 4 | 3.87, 2.99, 2.74 | 2.85 | 3.93 | 1.33 | 12% |

- **Muon on the queries and keys is what learns to copy.** After 3,000
  updates the model trained with Muon on every matrix is at 1.45 on edits.
  The one whose query and key projections were left to AdamW is at 2.76 and
  has not learned it. The laptop recipe says the same: a validation loss of
  2.29 with Muon on everything, and 3.07 to 3.09 with AdamW on queries and
  keys at one, two and four times the rates.
- **But Muon grows the attention scores.** Its step has the same size whatever
  the gradient, so in a model without QK-norm the scores rise with the
  learning rate and with every step: 63 after 1,000 updates at the recipe's
  rates and 120 after 3,000, 466 at twice the rates, 2,094 at four times
  them, where the model no longer fills in a single line.
- **Clipping the scores stops the breakdown and nothing more.** With every
  head held at 100 the run at four times the rates no longer falls apart
  (4.12 on files, not 4.60). It is no better than the recipe's rates either,
  and after 3,000 updates it is far behind them (3.46 against 2.95). So a
  model without QK-norm is trained at the recipe's rates, and the clip is a
  guard: at those rates it changed nothing in 1,000 updates, and in the
  laptop run the largest score stayed between 74 and 104 from the 500th
  update on.
- **QK-norm removes the problem, and that is what it is worth.** The scores
  stay under 30 at eight times the rates, every doubling helps, and after
  3,000 updates it leads by 0.10 on files and 0.12 on edits. That is the
  price of a model llama.cpp can run.
- **What is best after 1,000 updates is not what is best after 3,000.** AdamW
  on queries and keys at four times the rates had the lowest loss of any
  Llama at 1,000 updates, level with QK-norm at 6.3M parameters. In the
  laptop recipe, run for 3,000 updates at those rates, it never learned to
  copy. The comparisons in the two sections above are all at 1,000 updates.
- **AdamW alone** is best at 3e-3 and breaks down at 1e-2 the way Muon does at
  four times its rates. It was not run for 3,000 updates.
- **Label smoothing makes the model less sure of what it knows.** At 0.05 the
  losses are no better (4.20 on files) and the calibration error on files
  doubles, from 0.013 to 0.026. A model whose confidence decides what is
  shown should be trained without it.

**Confidence.** The calibration error is small in every run: 0.005 to 0.026
after 1,000 updates, and 0.042 and 0.023 in the two runs that learned to
copy. When one of these models says 50%, it is right about half the time.
None of them is sure of the rest of a line more than once in a hundred, so
how good confident completions are cannot be read from models this small.

### What this says for a large model

1. **Train a Llama with Muon on every matrix, at the recipe's rates, with its
   attention scores clipped.** That is what `--no-qk-norm` does. It is the
   form of this model a laptop can run, and after 3,000 updates it is 0.1
   behind the same model with QK-norm at four times the rates. A model that
   never had to leave this repository should keep QK-norm.
2. **Compare two ways of training after the model has learned to copy.** Runs
   of 1,000 updates ranked the optimizers wrongly.
3. **No label smoothing.**
4. **Half or more of the files cut for fill-in-the-middle, and edits in from
   the first step.** With a long context most commits fit, and an edit sample
   is longer than its file, so `--edit-rate` is there to keep edits from
   crowding out the rest.
5. **Short windows first.** Most of the run on 512 to 1,024 tokens, then the
   8,192 or more that reading a whole file takes: 87% of commits fit 8,192
   tokens and 46% fit 2,048.
6. **A vocabulary of 16,000 tokens or more.**
7. **More data, and cleaner.** CommitPack's TypeScript is about 3.6B tokens,
   a growing share of them later versions of a file already seen, and 7% of
   the commits are under the AGPL or LGPL.
8. **Watch the largest attention score in the log.** If it sits at the limit
   while the loss stalls, the learning rates are too high.

## Limits

- **Nothing here has run on a GPU.** Every number on this page is from a
  laptop CPU. Mixed precision, `torch.compile` and CUDA are the trainer's
  ordinary paths, but with a code model they are untested, and so is Apple's
  GPU.
- **The largest model trained here has 6.3M parameters.** The experiments
  compare ways of doing things at that size and below. They say which way to
  lean, not what a large model will score.
- **The 7B rung cannot be trained with this code.** Its weights, gradients
  and optimizer state are 98 GB before any activations, which needs the model
  sharded across several GPUs. That is not implemented.
- **There is not enough TypeScript in CommitPack for it either.** About a
  million commits, 3.6 billion tokens of file content if every version of
  every file is counted. That suits a model of a few hundred million
  parameters.
- **Clipping the attention scores was tried at 1.3M and 1.8M parameters.**
  The idea is the one the Kimi K2 report describes for training with Muon at
  very large sizes. This implementation has not run at size, on a GPU, or on
  several of them, where the processes have to agree on what to clip.
- **3,000 updates is as long as any run here.** That is long enough to see a
  model learn to copy and no longer.
- **Edits are taught from commit subjects.** One in six is under three words
  ("cleanup", "update docs"), and there are no conversations, tool calls or
  multi-file changes in the data. The tokens for them are reserved, not
  trained.
- **The exported model was checked in llama.cpp on a CPU**, at 1.3M
  parameters. Nothing larger has been exported.
