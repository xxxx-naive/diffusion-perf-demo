#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Run a 20-step single-A100 Crello LoRA smoke test.

Environment variables:
  MODEL_ID             SD1.5 model path
  TRAIN_DATA_DIR       imagefolder train directory
  PYTHON_BIN           default: $HOME/miniconda3/envs/diff2/bin/python
  CUDA_VISIBLE_DEVICES default: 0
EOF
  exit 0
fi

MODEL_ID="${MODEL_ID:-$HOME/.cache/modelscope/hub/models/AI-ModelScope/stable-diffusion-v1-5}"
TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-data/crello_lora/smoke/train}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/diff2/bin/python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES

mkdir -p results/train/raw outputs/lora/a100_bf16_smoke

"$PYTHON_BIN" -m accelerate.commands.launch --num_processes 1 \
  third_party/diffusers_examples/train_text_to_image_lora_profiled.py \
  --pretrained_model_name_or_path "$MODEL_ID" \
  --train_data_dir "$TRAIN_DATA_DIR" \
  --output_dir outputs/lora/a100_bf16_smoke \
  --config-id a100_bf16_smoke_20 \
  --metrics-csv results/train/raw/a100_bf16_smoke_20.csv \
  --env-json results/train/raw/a100_bf16_smoke_20_env.json \
  --resolution 512 \
  --train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --dataloader_num_workers 4 \
  --learning_rate 1e-4 \
  --max_train_steps 20 \
  --mixed_precision bf16 \
  --allow_tf32 \
  --warmup-steps-for-metrics 1 \
  2>&1 | tee results/train/raw/a100_bf16_smoke_20.log
