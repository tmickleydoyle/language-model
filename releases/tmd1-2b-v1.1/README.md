# tmd1-2b v1.1: single-file Python applications

**Training recipe, not a released checkpoint.** The target is a complete Python
file in one reply. This branch does not ship v1.1 weights. The [v1.0 model](../tmd1-2b/README.md)
is still the downloadable version. Increasing `num_ctx` on that model does not
change its trained context or make it a reliable application writer.

| Setting | v1.0 | v1.1 target |
| --- | ---: | ---: |
| Total positions | 1,024 | 4,096 |
| Default Ollama generation cap | 160 | 2,048 |
| RoPE frequency base | 10,000 | 41,829 |

Prompt, template, conversation history and generated Python share the window.
Start a fresh chat and keep the formatted request within 2,048 tokens to leave
room for a complete answer. The cap includes the stop token. There is no
multi-file project builder or automatic execution of model output.

## What the training examples cover

The application family is a standard-library reporting CLI. It accepts CSV or
JSON from a path or stdin, validates rows, filters and groups them, computes
statistics, writes a JSON or CSV report, and runs embedded tests on request.
A shorter family reads JSON records and prints one statistic. For example:

```text
Write a single Python file that reads a CSV of store and revenue from stdin
or a path. Group by store and report the count and median revenue. Skip
invalid records unless --strict is set. Support --minimum, --format json
or csv, and --self-test. Include main() and return only Python source.
```

These are variations on a narrow task, not evidence of general application
writing. The splits hold out field, group and metric combinations but share
program structure. Some prompts contain realistic sample records. Code and
stop tokens must fit intact; oversized examples are rejected, not truncated.

| Split | CLI files | Short scripts | Short chat and code replay | Longest sequence |
| --- | ---: | ---: | ---: | ---: |
| Train | 146 | 16 | 160 | 3,303 |
| Validation | 14 | 4 | 24 | 3,299 |

With the original tokenizer, CLI answers occupy 1,241 to 1,257 tokens including
the stop. The data covers 40 sequences above 3,000 tokens, not the entire
window. The 4,096 limit is a tested architectural boundary, not a measurement
of recall or code quality at that length.

## Train from the existing decoder

Run from this checkout's root. Use a Python environment with the repository
dependencies and `gguf` 0.19 installed. The local launcher uses macOS
`vm_stat` and requires a running, idle Ollama server on port 11434. It checks
for 14 GiB of free plus file-backed memory and 24.25 GiB of free disk before
loading the 2B decoder. It stops if a model becomes resident in Ollama, free
disk drops below 24 GiB, or swapouts grow by more than 128 MiB. Create a
`STOP` file in the course directory to cancel. Use fresh output paths.

Two local training artifacts are required:

- The exact v1.0 conversation GGUF, SHA-256
  `103bd6b0cfc22d9ab92893ddfbef212fd33a9e66e450bbc153caf98934d70d36`.
- The original training tokenizer directory containing `tokenizer.json`,
  fingerprint `9e45957d99fb7b65`. That file is not in the inference download.

On the development Mac, the existing v1.0 artifacts can be reused read-only:

```sh
export BASE="$HOME/.ollama/models/blobs/sha256-103bd6b0cfc22d9ab92893ddfbef212fd33a9e66e450bbc153caf98934d70d36"
export TOK=../language-model/models/tokenizer_python_2b
python3 scripts/prepare_applications.py --tokenizer "$TOK" --output data/applications-v11
python3 scripts/train_applications.py --base "$BASE" --tokenizer "$TOK" \
  --data data/applications-v11 --output data/pilot-v11
```

The trainer scales the RoPE base once for 64-dimensional heads using
`round(10000 * 4 ** (64 / 62))`. It recomputes frozen-prefix features at that
scale. Rank-32 adapters train on the last two blocks, then the last three if
validation needs it. Selection prioritizes complete teacher-forced application
matches, then lower validation loss. That metric does not test execution.

## Export and test after training

Only after the run produces `adapter.gguf` and `metrics.json`, with at least
26 GiB free for export, run:

```sh
python3 scripts/merge_conversation.py --base "$BASE" --pilot data/pilot-v11 \
  --output data/tmd1-2b-v1.1-Q5_0.gguf
cp releases/tmd1-2b-v1.1/Modelfile data/Modelfile.v11
ollama create tmd1-2b:1.1 -f data/Modelfile.v11
ollama show tmd1-2b:1.1
```

The merge copies frozen tensors unchanged, merges the adapted projections in
Q8_0 and sets the same context and RoPE metadata as training. Check that Ollama
reports 4,096 positions. Use a separate tag so v1.0 remains available.

Before release, test previously unseen requests with independent fixtures,
including malformed records, filters, empty inputs and late changes to a long
brief. Count truncated or invalid Python as failures. Review each generated
file before isolated execution. Recheck the v1.0 short-script and tool tasks
for regressions. No 2B application success rate is available yet.
