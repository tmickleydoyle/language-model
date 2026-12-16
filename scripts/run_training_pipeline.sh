#!/bin/bash
# Full autocomplete training pipeline with stage skipping and Drive support.
# Run inside tmux with caffeinate to prevent sleep.
#
# Usage:
#   tmux new-session -s train
#   caffeinate -dims ./scripts/run_training_pipeline.sh
#
# For Google Colab with Drive persistence:
#   PIPELINE_BASE_DIR=/content/drive/MyDrive/autocomplete bash scripts/run_training_pipeline.sh
#
set -euo pipefail

cd "$(dirname "$0")/.."
PROJECT_ROOT="$(pwd)"

echo "============================================================"
echo "Autocomplete Training Pipeline"
echo "Project root: $PROJECT_ROOT"
echo "Started: $(date)"
echo "============================================================"

# If PIPELINE_BASE_DIR is set, symlink data/model dirs to Drive
if [ -n "${PIPELINE_BASE_DIR:-}" ]; then
    echo "Using external base dir: $PIPELINE_BASE_DIR"
    mkdir -p "$PIPELINE_BASE_DIR/data/autocomplete/cache"
    mkdir -p "$PIPELINE_BASE_DIR/data/tokenized_autocomplete"
    mkdir -p "$PIPELINE_BASE_DIR/models/tokenizer_autocomplete"
    mkdir -p "$PIPELINE_BASE_DIR/autocomplete_model"

    # Create parent dirs and symlinks (remove existing symlinks first)
    for pair in \
        "data/autocomplete:$PIPELINE_BASE_DIR/data/autocomplete" \
        "data/tokenized_autocomplete:$PIPELINE_BASE_DIR/data/tokenized_autocomplete" \
        "models/tokenizer_autocomplete:$PIPELINE_BASE_DIR/models/tokenizer_autocomplete" \
        "autocomplete_model:$PIPELINE_BASE_DIR/autocomplete_model"; do
        local_path="${pair%%:*}"
        drive_path="${pair#*:}"
        mkdir -p "$(dirname "$PROJECT_ROOT/$local_path")"
        if [ -L "$PROJECT_ROOT/$local_path" ]; then
            rm "$PROJECT_ROOT/$local_path"
        fi
        if [ ! -e "$PROJECT_ROOT/$local_path" ]; then
            ln -s "$drive_path" "$PROJECT_ROOT/$local_path"
            echo "  Linked $local_path -> $drive_path"
        else
            echo "  Skipping link for $local_path (real directory exists)"
        fi
    done
fi

# Step 1: Download data
echo ""
if [ -f "$PROJECT_ROOT/data/autocomplete/train.jsonl" ] && [ -f "$PROJECT_ROOT/data/autocomplete/val.jsonl" ]; then
    echo "[1/4] SKIP: Data already exists in data/autocomplete/"
else
    echo "[1/4] Downloading and preparing data..."
    python3 scripts/download_autocomplete_data.py
fi

# Step 2: Train tokenizer
echo ""
if [ -d "$PROJECT_ROOT/models/tokenizer_autocomplete" ] && [ "$(ls -A "$PROJECT_ROOT/models/tokenizer_autocomplete" 2>/dev/null)" ]; then
    echo "[2/4] SKIP: Tokenizer already exists in models/tokenizer_autocomplete/"
else
    echo "[2/4] Training 24K BPE tokenizer..."
    python3 scripts/train_autocomplete_tokenizer.py --vocab-size 24000
fi

# Step 3: Pre-tokenize
echo ""
if [ -f "$PROJECT_ROOT/data/tokenized_autocomplete/train.bin" ]; then
    echo "[3/4] SKIP: Tokenized data already exists"
else
    echo "[3/4] Pre-tokenizing data..."
    python3 scripts/pretokenize_autocomplete.py
fi

# Step 4: Train model
echo ""
RESUME_FLAG=""
if [ -f "$PROJECT_ROOT/autocomplete_model/latest_checkpoint.pth" ]; then
    echo "[4/4] Resuming training from latest checkpoint..."
    RESUME_FLAG="--resume $PROJECT_ROOT/autocomplete_model/latest_checkpoint.pth"
else
    echo "[4/4] Training hybrid DeltaNet+GQA model (~52M params)..."
fi
python3 scripts/train_autocomplete.py $RESUME_FLAG

echo ""
echo "============================================================"
echo "Pipeline complete: $(date)"
echo "============================================================"
