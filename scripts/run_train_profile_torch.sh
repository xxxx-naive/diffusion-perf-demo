#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Run a short torch.profiler LoRA training trace.

Environment variables:
  MODEL_ID             SD1.5 model path
  TRAIN_DATA_DIR       imagefolder train directory
  PYTHON_BIN           default: $HOME/miniconda3/envs/diff2/bin/python
  CUDA_VISIBLE_DEVICES default: 0
  CONFIG_ID            default: a100_bf16_profile_torch
  DATALOADER_NUM_WORKERS default: 4
  MAX_TRAIN_STEPS      default: 12
  TRACE_OUTPUT         default: traces/train/torch/lora_train_trace.json
EOF
  exit 0
fi

MODEL_ID="${MODEL_ID:-$HOME/.cache/modelscope/hub/models/AI-ModelScope/stable-diffusion-v1-5}"
TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-data/crello_lora/smoke/train}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/diff2/bin/python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
CONFIG_ID="${CONFIG_ID:-a100_bf16_profile_torch}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-12}"
TRACE_OUTPUT="${TRACE_OUTPUT:-traces/train/torch/lora_train_trace.json}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/lora/$CONFIG_ID}"
METRICS_CSV="${METRICS_CSV:-results/train/raw/$CONFIG_ID.csv}"
LOG_PATH="${LOG_PATH:-results/train/raw/$CONFIG_ID.log}"
export CUDA_VISIBLE_DEVICES

mkdir -p results/train/raw "$(dirname "$TRACE_OUTPUT")" "$OUTPUT_DIR"

"$PYTHON_BIN" -m accelerate.commands.launch --num_processes 1 \
  third_party/diffusers_examples/train_text_to_image_lora_profiled.py \
  --pretrained_model_name_or_path "$MODEL_ID" \
  --train_data_dir "$TRAIN_DATA_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --config-id "$CONFIG_ID" \
  --metrics-csv "$METRICS_CSV" \
  --resolution 512 \
  --train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --dataloader_num_workers "$DATALOADER_NUM_WORKERS" \
  --learning_rate 1e-4 \
  --max_train_steps "$MAX_TRAIN_STEPS" \
  --mixed_precision bf16 \
  --allow_tf32 \
  --profile-torch \
  --profile-output "$TRACE_OUTPUT" \
  --profile-wait 1 \
  --profile-warmup 1 \
  --profile-active 3 \
  --profile-repeat 1 \
  2>&1 | tee "$LOG_PATH"
