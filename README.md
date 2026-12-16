# GPT Language Model

A PyTorch implementation of GPT (Generative Pre-trained Transformer) models with modern architecture improvements and a clean, simple interface.

## Quick Start

### Setup
```bash
git clone https://github.com/tmickleydoyle/language-model.git
cd language-model
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Basic Usage

#### 1. Train a Model
```bash
# Train on a single file
python train.py example/raw/science_article_01.txt -o my_model

# Train on all files in directory  
python train.py example/raw/ -o comprehensive_model
```

#### 2. Fine-tune on Q&A Data  
```bash
python fine-tune.py my_model example/fine-tuned/story_qa_dataset.json -o fine_tuned_model
```

#### 3. Ask Questions
```bash
python ask.py fine_tuned_model --interactive
```

## Model Architecture

One decoder block is used at every size; only the numbers in the config change.

- **Pre-norm residual blocks** with RMSNorm
- **Grouped-query attention** with QK-norm, using PyTorch's fused `scaled_dot_product_attention`
- **RoPE** rotary position embeddings, applied along the sequence axis and shared by all layers
- **SwiGLU** feed-forward, or a **mixture of SwiGLU experts** (`use_moe`) for the largest models
- **Tied** input/output embeddings
- **Key/value cache** for generation and optional **gradient checkpointing** for training

Checkpoints record an architecture version. Checkpoints saved before version 2
(which fixed RoPE and initialisation) are refused on load and have to be retrained.

## Configuration Options

```python
from src.config import Config

config = Config(
    n_embd=512,        # Embedding dimension
    n_head=8,          # Query heads
    n_kv_head=2,       # Key/value heads (n_head // 4 if omitted)
    n_layer=6,         # Transformer blocks
    block_size=1024,   # Context window
    vocab_size=32000,  # Vocabulary size
)
config.parameter_count()   # {"total": ..., "active": ..., "embedding": ...}
```

Unknown fields raise instead of being ignored, both in the constructor and on
assignment. Constructing a `Config` has no side effects; call
`config.seed_everything()` to seed the RNGs.

### Scale ladder

`Config.scale_preset(name)` returns the model shape for one rung:

| Rung | Width | Layers | Heads (q/kv) | Context | Feed-forward | Parameters |
|------|-------|--------|--------------|---------|--------------|------------|
| 2M   | 128   | 4      | 4 / 1        | 512     | dense        | 1.8M  |
| 20M  | 384   | 9      | 6 / 2        | 512     | dense        | 20.3M |
| 200M | 1024  | 16     | 16 / 4       | 2048    | dense        | 210M  |
| 2B   | 2304  | 32     | 36 / 9       | 4096    | dense        | 1.93B |
| 20B  | 5120  | 70     | 40 / 10      | 8192    | dense        | 20.0B |
| 200B | 6144  | 64     | 48 / 12      | 16384   | 32 experts, 2 active  | 200B (18.9B active) |
| 2T   | 8192  | 96     | 64 / 16      | 32768   | 128 experts, 8 active | 1.99T (141B active) |

Rungs up to 200M have been built and trained for a few steps on CPU. The larger
rungs are parameter arithmetic only and have never been instantiated.

## Training a language model

```bash
python scripts/download_autocomplete_data.py     # data/autocomplete/{train,val}.jsonl
python scripts/pretokenize_autocomplete.py       # data/tokenized_autocomplete/{train,val}.bin + meta.json
python scripts/train_autocomplete.py             # autocomplete preset
python scripts/train_autocomplete.py --scale 200M --max_steps 50000
torchrun --nproc_per_node 4 scripts/train_autocomplete.py --scale 200M   # DistributedDataParallel
```

Tokens are stored as two-byte integers and read through a memory map. The loop
(`src/training/lm_trainer.py`) is step based, checkpoints atomically every
`--checkpoint_interval` steps and resumes exactly. Every `TrainConfig` field is a
command-line flag. The ones that trade speed against memory:

| Flag | Effect |
|------|--------|
| `--precision auto\|fp32\|bf16\|fp16` | Mixed precision; `auto` picks bf16 on CUDA and fp32 elsewhere |
| `--no-chunked_loss` | Hold the logits of the whole batch: a few percent faster, more memory |
| `--gradient_checkpointing` | Recompute block activations in backward: far less memory, slower steps |
| `--compile` | `torch.compile` the model |

Training above roughly 5B parameters needs sharded training (FSDP or similar),
which is not implemented.

### Try a model in the browser

```bash
python scripts/serve_autocomplete.py --checkpoint autocomplete_model_small/best_model.pth
# open http://127.0.0.1:8765
```

A one-minute recording is in `demo/autocomplete-learning.mp4`.

- **Suggestions.** Type a prompt and the continuation appears inline; Tab accepts
  it, Esc dismisses it. A half-typed word is continued: the model reads up to the
  last word boundary and may only produce tokens that spell out what was typed
  after it.
- **Confidence.** A suggestion stops before the first token the model gives less
  than 50% probability (adjustable under Settings), so an unsure model suggests
  a word or nothing rather than a guess.
- **Learning.** Enter sends the prompt and the model learns from it: a working
  copy is fine-tuned for a few steps on the three most recently sent prompts,
  always restarting from the trained weights. After sending "what is the capital
  of Ohio?", typing "The capital o" suggests "f Ohio". Suggestions that come from
  what it learned are marked "Personal", next to what the trained model would
  have said.
- **Control.** "Learn from these" switches between the adapted and the trained
  model; "Forget all" resets it.

Learning is pattern learning, not lookup, so it shifts the whole model a little:
with the 2.8M-parameter model each learned prompt costs some accuracy elsewhere,
which the confidence threshold mostly hides as shorter suggestions. Sent prompts
are stored in `data/sent_prompts.jsonl` (gitignored), in the same format as the
training corpora. The server uses only the standard library and binds to
localhost.

## Project Structure

```
language-model/
├── src/                     # Source code modules
│   ├── config.py            # Configuration management
│   ├── model/               # GPT model implementation
│   ├── tokenizer/           # BPE tokenizer
│   ├── data/                # Dataset handling
│   ├── training/            # Training infrastructure
│   └── utils/               # Utility functions
├── tests/                   # Test suite
├── example/                 # Training datasets
│   ├── raw/                 # Raw text for training
│   └── fine-tuned/          # Q&A datasets
├── train.py                 # Main training script
├── fine-tune.py             # Fine-tuning script
├── ask.py                   # Interactive Q&A script
└── README.md                # This file
```

## Usage Guide

### Training a Model

Train a GPT model from scratch:

```bash
# Basic training (uses modern architecture by default)
python train.py example/raw/science_article_01.txt -o my_model

# Custom model configuration
python train.py example/raw/ \
    --embedding-dim 512 \
    --num-heads 8 \
    --num-layers 6 \
    --context-size 1024 \
    --batch-size 16 \
    --epochs 10 \
    -o custom_model

# Memory-efficient training (smaller model)
python train.py example/raw/ \
    --embedding-dim 256 \
    --num-heads 8 \
    --num-layers 4 \
    --context-size 512 \
    --batch-size 32 \
    --epochs 5 \
    -o small_model
```

**Training Options:**
- `--embedding-dim`: Model dimension (default: 128)
- `--num-heads`: Number of attention heads (default: 4)  
- `--num-layers`: Number of transformer layers (default: 3)
- `--context-size`: Context window size (default: 128)
- `--epochs`: Training epochs (default: 50)
- `--batch-size`: Batch size (default: 16)
- `--learning-rate`: Learning rate (default: 5e-4)
- `--dropout`: Dropout rate (default: 0.3)
- `-o, --output`: Output directory name

### Fine-tuning a Model

Fine-tune a trained model on Q&A data:

```bash
# Basic fine-tuning
python fine-tune.py my_model example/fine-tuned/story_qa_dataset.json -o fine_tuned_model

# Custom fine-tuning parameters
python fine-tune.py my_model example/fine-tuned/story_qa_dataset.json \
    --epochs 10 \
    --batch-size 8 \
    --learning-rate 1e-5 \
    -o specialized_model
```

**Fine-tuning Options:**
- `--epochs`: Number of training epochs (default: 8)
- `--batch-size`: Batch size (default: 4)
- `--learning-rate`: Learning rate (default: 1e-5)
- `-o, --output`: Output directory name

### Using Your Trained Model

Interact with your trained model:

```bash
# Interactive chat mode
python ask.py my_model --interactive

# Ask a single question
python ask.py my_model --question "What is machine learning?"

# Process questions from file
python ask.py my_model --file questions.txt

# Adjust generation settings
python ask.py my_model --interactive --temperature 0.7
```

**Generation Options:**
- `--interactive`: Start interactive chat session
- `--question`: Ask a single question and exit
- `--file`: Process questions from a text file
- `--temperature`: Randomness in generation (0.1=focused, 1.0=creative)

## Data Formats

### Training Data
Plain text files for training. You can use:
- Single files: `example/raw/science_article_01.txt`
- Directories: `example/raw/` (trains on all .txt files)
- Your own text files

### Fine-tuning Data
JSON format with instruction-output pairs:
```json
[
    {
        "instruction": "What is the capital of France?",
        "output": "The capital of France is Paris."
    },
    {
        "instruction": "Explain photosynthesis.",
        "output": "Photosynthesis is the process by which plants convert sunlight into energy using chlorophyll..."
    }
]
```

## Development

### Running Tests
```bash
source venv/bin/activate
pytest
```

### Code Quality
```bash
# Format code
black .

# Type checking  
mypy src/

# Linting
flake8 src/
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- See `requirements.txt` for complete dependency list

## Troubleshooting

### Common Issues

**Training is slow**: Reduce model size with `--embedding-dim 256 --num-layers 4`

**Out of memory**: Reduce `--batch-size` or `--context-size`

**Poor results**: Try more training data, longer training (`--epochs`), or larger model

**Generation issues**: Adjust `--temperature` (lower=more focused, higher=more creative)
