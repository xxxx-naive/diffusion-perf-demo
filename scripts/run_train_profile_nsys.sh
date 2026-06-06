#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Run a short Nsight Systems LoRA training trace.

Environment variables:
  MODEL_ID             SD1.5 model path
  TRAIN_DATA_DIR       imagefolder train directory
  PYTHON_BIN           default: $HOME/miniconda3/envs/diff2/bin/python
  CUDA_VISIBLE_DEVICES default: 0
  CONFIG_ID            default: a100_bf16_profile_nsys
  DATALOADER_NUM_WORKERS default: 4
  MAX_TRAIN_STEPS      default: 20
  NSYS_OUTPUT          default: traces/train/nsys/a100_bf16_lora_train
EOF
  exit 0
fi

MODEL_ID="${MODEL_ID:-$HOME/.cache/modelscope/hub/models/AI-ModelScope/stable-diffusion-v1-5}"
TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-data/crello_lora/smoke/train}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/diff2/bin/python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
CONFIG_ID="${CONFIG_ID:-a100_bf16_profile_nsys}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-20}"
NSYS_OUTPUT="${NSYS_OUTPUT:-traces/train/nsys/a100_bf16_lora_train}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/lora/$CONFIG_ID}"
METRICS_CSV="${METRICS_CSV:-results/train/raw/$CONFIG_ID.csv}"
LOG_PATH="${LOG_PATH:-results/train/raw/$CONFIG_ID.log}"
export CUDA_VISIBLE_DEVICES

if ! command -v nsys >/dev/null 2>&1; then
  echo "nsys not found on PATH. Add Nsight Systems to PATH before running this script." >&2
  exit 1
fi

mkdir -p results/train/raw "$(dirname "$NSYS_OUTPUT")" "$OUTPUT_DIR"

nsys profile \
  -t cuda,nvtx,cudnn,cublas,osrt \
  -o "$NSYS_OUTPUT" \
  --force-overwrite true \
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
  2>&1 | tee "$LOG_PATH"
