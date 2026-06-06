#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Train the main Crello LoRA quality sanity-check run, evaluate validation loss,
and generate a base-vs-LoRA prompt grid.

Environment variables:
  MODEL_ID             SD1.5 model path
  TRAIN_DATA_DIR       main train imagefolder
  VAL_DATA_DIR         main validation imagefolder
  PYTHON_BIN           default: $HOME/miniconda3/envs/diff2/bin/python
  QUALITY_STEPS        default: 400
  CUDA_VISIBLE_DEVICES default: 0
EOF
  exit 0
fi

MODEL_ID="${MODEL_ID:-$HOME/.cache/modelscope/hub/models/AI-ModelScope/stable-diffusion-v1-5}"
TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-data/crello_lora/main/train}"
VAL_DATA_DIR="${VAL_DATA_DIR:-data/crello_lora/main/val}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/diff2/bin/python}"
QUALITY_STEPS="${QUALITY_STEPS:-400}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES

mkdir -p results/train/raw results/train/eval results/train/images outputs/lora/a100_bf16_quality_main

"$PYTHON_BIN" scripts/evaluate_lora_validation_loss.py \
  --model-id "$MODEL_ID" \
  --val-data-dir "$VAL_DATA_DIR" \
  --config-id base_before_lora \
  --output-csv results/train/eval/lora_validation_loss.csv \
  --summary-json results/train/eval/base_before_lora_summary.json \
  --dtype bf16 \
  --batch-size 1 \
  --max-eval-samples 64

"$PYTHON_BIN" -m accelerate.commands.launch --num_processes 1 \
  third_party/diffusers_examples/train_text_to_image_lora_profiled.py \
  --pretrained_model_name_or_path "$MODEL_ID" \
  --train_data_dir "$TRAIN_DATA_DIR" \
  --output_dir outputs/lora/a100_bf16_quality_main \
  --config-id a100_bf16_quality_main \
  --metrics-csv results/train/raw/a100_bf16_quality_main.csv \
  --env-json results/train/raw/a100_bf16_quality_main_env.json \
  --resolution 512 \
  --train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --dataloader_num_workers 4 \
  --learning_rate 1e-4 \
  --max_train_steps "$QUALITY_STEPS" \
  --mixed_precision bf16 \
  --allow_tf32 \
  --warmup-steps-for-metrics 1 \
  2>&1 | tee results/train/raw/a100_bf16_quality_main.log

"$PYTHON_BIN" scripts/evaluate_lora_validation_loss.py \
  --model-id "$MODEL_ID" \
  --val-data-dir "$VAL_DATA_DIR" \
  --lora-dir outputs/lora/a100_bf16_quality_main \
  --config-id lora_after_training \
  --output-csv results/train/eval/lora_validation_loss.csv \
  --summary-json results/train/eval/lora_after_training_summary.json \
  --dtype bf16 \
  --batch-size 1 \
  --max-eval-samples 64

"$PYTHON_BIN" scripts/generate_lora_comparison_grid.py \
  --model-id "$MODEL_ID" \
  --lora-dir outputs/lora/a100_bf16_quality_main \
  --val-data-dir "$VAL_DATA_DIR" \
  --output results/train/images/lora_comparison_grid.png \
  --dtype bf16 \
  --steps 20 \
  --num-prompts 8
