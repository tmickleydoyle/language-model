---
language:
- en
pipeline_tag: text-generation
tags:
- gguf
- ollama
- python
- code
- tool-calling
- experimental
---

# tmd1-2b: Python scripts and statistics requests

**tmd1-2b drafts short Python scripts for simple calculations on lists of numbers.**
It is an experimental English model with 1.99 billion parameters, trained from
scratch. Give it one operation, the input format and the output you want.

## What can it do?

| Your goal | What to expect |
| --- | --- |
| Write a small Python script | Ask for a sum, mean, median, minimum, maximum or count. The tested scripts read a nonempty JSON list from standard input and print one number. Review the code before running it. |
| Ask for a statistic in an application | If the application offers `calculate_statistics`, the model can request an operation such as `median`. The application must check the request and calculate the answer. |
| Get an exact number from plain chat | **Not reliable.** Without tools, only 2 of 81 answers were exact. Use Python or a calculator instead. |
| Work with files or run code | The model generates text. It cannot open a spreadsheet, inspect your files or run a script on its own. |

In a local test, **19 of 24 generated Python scripts passed all four test inputs**.
These tasks covered six simple operations, not general software development.
This release has not demonstrated reliable multi-step analysis, general chat,
code completion or fill-in-the-middle generation.

## Quick start with Ollama

For a private repository, you need access to the model and must register your
[Ollama public SSH key with Hugging Face](https://huggingface.co/docs/hub/ollama#run-private-ggufs-from-the-hugging-face-hub).
Signing in with the Hugging Face CLI alone does not authenticate Ollama. If you
cannot use SSH authentication, use the manual download instructions below.

```sh
ollama pull hf.co/tmickleydoyle/tmd1-2b
ollama show hf.co/tmickleydoyle/tmd1-2b
ollama run hf.co/tmickleydoyle/tmd1-2b 'could you write Python to print the sum of a nonempty list of numbers? read json from stdin and output a single number'
```

The repository contains one GGUF. The pull uses the root-level `template` and
`params` files. Look for `completion` and `tools` in the output of `ollama show`.
For the examples below, use `hf.co/tmickleydoyle/tmd1-2b` as the model name if
you pulled directly, or `tmd1-2b:conversation` if you imported manually.

## Files

| File | Purpose |
| --- | --- |
| `tmd1-2b-conversation-Q5_0.gguf` | Self-contained decoder, tokenizer and merged update; 1,452,986,912 bytes (about 1.35 GiB) |
| `template` | Go chat template for direct Ollama pulls, including the tool-call format |
| `params` | Ollama generation defaults, context limit and stop tokens in JSON |
| `Modelfile` | Equivalent recipe for a manual import from the downloaded GGUF |
| `README.md` | Setup, worked examples, measurements and limitations |

The weights belong in the model repository, **not** in the source checkout.
This build needs no base model, adapter download, custom Python model class or
remote code. It is not the older `:tools` or `:latest` build. It does not include
a separate span-copy head, tool implementations, training data or optimizer state.

## Manual download and import with Ollama

Use a running local Ollama server (tested with 0.40.25 on an M1 Pro with 32 GiB
unified memory). The GGUF size is not the memory requirement. Allow space for
the download, Ollama's own storage, context cache and runtime buffers.

1. Download **both** the GGUF and `Modelfile` from the same Hub revision into
   an empty directory. Use the Files tab, or the following Python example with
   `huggingface_hub` installed. For a private repository, sign in first with a
   read-capable account.

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="tmickleydoyle/tmd1-2b",
    allow_patterns=["tmd1-2b-conversation-Q5_0.gguf", "Modelfile", "README.md"],
    local_dir="tmd1-2b",
)
```

2. Open a terminal in the downloaded directory. Verify the checksum **before**
   importing. The command below works on macOS; on Linux use `sha256sum`.

```sh
shasum -a 256 tmd1-2b-conversation-Q5_0.gguf
ollama list
```

Expected SHA-256:

```text
103bd6b0cfc22d9ab92893ddfbef212fd33a9e66e450bbc153caf98934d70d36
```

3. If the checksum matches and the local name is unused, import it. If that
   name is already taken by a different model, choose a fresh tag throughout.

```sh
ollama create tmd1-2b:conversation -f Modelfile
ollama show tmd1-2b:conversation
```

Look for `completion` and `tools`. Use the supplied template rather than a
bare GGUF import: it controls which tool header is present. The local tag is
not an Ollama registry address. Running it before creation may trigger a pull.

## Draft a Python script

```sh
ollama run tmd1-2b:conversation 'could you write Python to print the sum of a nonempty list of numbers? read json from stdin and output a single number'
```

Here is the actual completion recorded for that prompt using the local chat
API with no tools, temperature 0 and a 120-token generation limit:

```python
import json
import sys

a = json.load(sys.stdin)
result = sum(a)
print(json.dumps(result))
```

For `[-15, -108, -15]`, the expected output is `-138`. This script assumes a
nonempty list of numbers. Inspect the generated source and test against known
inputs before running it. Do not pipe a model response into a shell or Python.

## Ask for a calculation safely

Ollama does not execute functions for you. The Python 3 example below offers one
read-only function and accepts **only a single median proposal for this fixed
request**. It rejects text answers, malformed calls and extra arguments. The
host, not the model, supplies the values and calculates the result. A refusal
or validation failure is not a numerical answer.

```python
import json
from statistics import median
from urllib.request import ProxyHandler, Request, build_opener

values = [1, 2, 3]
question = "what is the median of " + ", ".join(map(str, values))
function = {
    "name": "calculate_statistics",
    "description": "Request statistics on the numbers in the question.",
    "parameters": {
        "type": "object",
        "properties": {
            "operations": {
                "type": "array",
                "items": {"type": "string", "enum": ["median"]},
                "minItems": 1,
                "maxItems": 1,
            }
        },
        "required": ["operations"],
        "additionalProperties": False,
    },
}
body = {
    "model": "tmd1-2b:conversation",
    "messages": [{"role": "user", "content": question}],
    "tools": [{"type": "function", "function": function}],
    "stream": False,
}
request = Request(
    "http://127.0.0.1:11434/api/chat",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
with build_opener(ProxyHandler({})).open(request, timeout=60) as reply:
    result = json.load(reply)
message = result["message"]
calls = message.get("tool_calls", [])
if (
    not result.get("done")
    or result.get("done_reason") != "stop"
    or message.get("content", "").strip()
    or len(calls) != 1
    or calls[0]["function"]["name"] != "calculate_statistics"
    or calls[0]["function"]["arguments"] != {"operations": ["median"]}
):
    raise RuntimeError("No validated median call; nothing executed")
print(median(values))
```

The expected host result for an accepted call is `2`. Do not reuse a fixed
median check for arbitrary requests. Validate the full intent, operation set,
units, input scope and denominators independently. Never dispatch arbitrary
function names or grant shell, filesystem or write access. Keep sensitive data
out of prompts: this example sends the list to the local Ollama process.

The template advertises `calculate_statistics` when supplied; otherwise it
recognizes `column_stats` and `describe_dataset` for separate dataset workflows.
It does not teach arbitrary tools from their schemas. Plain `ollama run` does
not supply these tools. For follow-ups, restate the numbers and operation;
reliable conversation history is not a property of the weights.

## Evaluation

Local, generated English prompts held out from this pilot, not a public benchmark
or a sample of human traffic. Earlier corpora were not exhaustively checked for
overlap. Generated wording and related templates limit generalization.

| Test | Earlier tools build | This build |
| --- | ---: | ---: |
| Python programs passing all four fixtures | 15/24 | 19/24 |
| Direct answers matching one exact number, without tools | 0/81 | 2/81 |

- The Python test used four phrasings each for sum, median, mean, maximum,
  minimum and count. Programs read nonempty JSON lists from stdin and printed
  one number. Each distinct compiled candidate was manually reviewed before
  isolated execution. This build passed 76/96 fixtures. Three median scripts
  missed imports and two other scripts calculated the wrong statistic.
- Direct answers used 80 single-operation prompts plus one median regression,
  with an 18-token cap and normal stop required. This is a separate check, not
  81 additional independent benchmark tasks.
- **Separate application test, not a model-only score:** a client that checked
  proposals, retried some requests and calculated values itself answered 325
  of 416 supported questions, withholding 91. No wrong calls were observed on
  that set. The client was revised after seeing the original results. Its
  performance is not reproduced by the bare GGUF or the short example above.
- No claim of general Python proficiency, reliable financial advice, safe
  autonomous execution, or prefix/infill accuracy for this export. It can drop
  fields, confuse operations, invent numbers, miss imports and truncate code.

## Architecture and training

| Property | Value |
| --- | --- |
| Architecture | Causal Llama-compatible decoder, RMSNorm, SwiGLU, RoPE, tied embeddings |
| Decoder parameters | 1,991,395,584 |
| Layers / width / feed-forward width | 32 / 2,304 / 6,912 |
| Query / key-value heads | 36 / 9, head dimension 64 |
| Tokenizer | Byte-level BPE, 16,384 entries, ChatML-style turns |
| Context | 1,024 tokens total, including template, history and output |
| Default generation | 160 tokens, temperature 0, repeat penalty 1 |
| Quantization | Q5_0 matrices in the first 29 blocks, Q8_0 embeddings and last three blocks, FP32 norms |

The decoder started in a scratch training project, not from downloaded pretrained
weights. Earlier work used rotating block updates. Recovery of a damaged local
checkpoint retained the embeddings and 15 blocks; 17 blocks were initialized as
residual identities before further training. This is not a fully pretrained
general-purpose model.

The final pilot continued the project's Q8_0 tool model with rank-32 LoRA,
initially on two blocks and then three. It used 3,815,424 adapter parameters,
5,450 training and 545 validation examples, and 1,828 optimizer updates over four
epochs. The selected fourth epoch matched 399/545 teacher-forced targets. This is
not generation accuracy. The exported weights include the merged update.

Training included generated statistics, arithmetic, business questions, requests
for clarification, follow-ups, Python programs, and earlier reviewed teacher
wording. A local `gpt-oss:20b` contributed text, not weights. Earlier work used a
screened, selected and reformatted subset of NVIDIA's
[OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct/tree/8f3ba5bafe4d6e8db46082cf7ae6741bc370604d)
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). This attribution
applies to that data source. Neither it nor the source-code license grants a
separate license for these weights.

## Troubleshooting

- **Pull denied or model not found:** confirm that you have read access and that
  the Ollama public SSH key is linked to the same account. Never share the
  private key. If the pull still fails, try the manual import.
- **No Modelfile or GGUF:** check the current directory, exact filename, file
  size and checksum. A Git LFS pointer is not the weights.
- **Model does not support tools:** verify the local tag and recreate under a
  fresh name with the matching template. Do not substitute an older tag.
- **Missing or incorrect operation:** reject the call. Try one operation at a
  time and repeat the explicit list. Do not trust a plausible fallback number.
- **Truncated response:** shorten the prompt and start a fresh conversation.
  The context budget is shared, not 1,024 input plus 1,024 output tokens.
