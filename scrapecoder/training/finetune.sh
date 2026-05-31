#!/bin/bash
# Fine-tune Qwen2.5-Coder-7B-Instruct with LoRA on Apple M4 via MLX.
# Prerequisites: pip install mlx-lm
# Run from project root: bash training/finetune.sh

set -e

MODEL="mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
ADAPTERS="training/adapters"
TRAIN_FILE="training/train.jsonl"
VALID_FILE="training/valid.jsonl"

# Timestamped log file — captures all mlx_lm output for debugging
mkdir -p logs/training
LOG_FILE="logs/training/finetune_$(date +%Y%m%d_%H%M%S).log"

log() {
  echo "$1" | tee -a "$LOG_FILE"
}

log "=== ScrapeCoder Fine-tune ==="
log "Date:         $(date)"
log "Model:        $MODEL"
log "Adapters:     $ADAPTERS"
log "Batch:        4  |  Iters: 600  |  LR: 2e-4"
log "LoRA:         rank=16  alpha=32  dropout=0.05  layers=16"
log "Config:       training/config.yaml"
log "Log file:     $LOG_FILE"
log ""

# Validate required data files exist before downloading the model
if [ ! -f "$TRAIN_FILE" ]; then
  log "ERROR: $TRAIN_FILE not found."
  log "Run:   python training/prepare_mlx_data.py"
  exit 1
fi
if [ ! -f "$VALID_FILE" ]; then
  log "WARNING: $VALID_FILE not found. Training will proceed without validation."
fi

log "Starting LoRA fine-tune..."

mlx_lm.lora -c training/config.yaml 2>&1 | tee -a "$LOG_FILE"

log ""
log "=== Training Complete ==="

# Verify adapters were actually written
if [ -d "$ADAPTERS" ] && [ "$(ls -A "$ADAPTERS" 2>/dev/null)" ]; then
  log "Adapter files:"
  ls -lh "$ADAPTERS" | tee -a "$LOG_FILE"
else
  log "WARNING: Adapter directory is empty or missing: $ADAPTERS"
fi

log "Log saved to: $LOG_FILE"
log "Next: python training/upload_to_hub.py --repo your-username/scrapecoder-qwen25-7b"
