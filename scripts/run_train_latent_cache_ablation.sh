#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'EOF'
Run a small online-imagefolder vs latent-cache LoRA training ablation.
The online baseline and cache both use VAE latent mode to keep the comparison one-factor.

Environment variables:
  MODEL_ID             SD1.5 model path
  TRAIN_DATA_DIR       default: data/crello_lora/pilot/train
  CACHE_DIR            default: data/crello_latents/pilot_train_512_bf16_center_mode
  PYTHON_BIN           default: $HOME/miniconda3/envs/diff2/bin/python
  CUDA_VISIBLE_DEVICES default: 0
  STEPS                default: 120
EOF
  exit 0
fi

MODEL_ID="${MODEL_ID:-$HOME/.cache/modelscope/hub/models/AI-ModelScope/stable-diffusion-v1-5}"
TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-data/crello_lora/pilot/train}"
CACHE_DIR="${CACHE_DIR:-data/crello_latents/pilot_train_512_bf16_center_mode}"
PYTHON_BIN="${PYTHON_BIN:-$HOME/miniconda3/envs/diff2/bin/python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
STEPS="${STEPS:-120}"
export CUDA_VISIBLE_DEVICES

mkdir -p results/train/raw results/train/tables results/train/latent_cache outputs/lora

if [[ ! -f "$CACHE_DIR/latents.pt" || ! -f "$CACHE_DIR/input_ids.pt" || ! -f "$CACHE_DIR/metadata.json" ]]; then
  "$PYTHON_BIN" scripts/cache_train_latents.py \
    --model-id "$MODEL_ID" \
    --train-data-dir "$TRAIN_DATA_DIR" \
    --output-dir "$CACHE_DIR" \
    --resolution 512 \
    --batch-size 8 \
    --num-workers 0 \
    --dtype bf16 \
    --cache-dtype bf16 \
    --latent-stat mode \
    --center-crop \
    --overwrite
fi

run_case() {
  local config_id="$1"
  local workers="$2"
  shift 2
  "$PYTHON_BIN" -m accelerate.commands.launch --num_processes 1 \
    third_party/diffusers_examples/train_text_to_image_lora_profiled.py \
    --pretrained_model_name_or_path "$MODEL_ID" \
    --train_data_dir "$TRAIN_DATA_DIR" \
    --output_dir "outputs/lora/$config_id" \
    --config-id "$config_id" \
    --metrics-csv "results/train/raw/$config_id.csv" \
    --env-json "results/train/raw/${config_id}_env.json" \
    --resolution 512 \
    --center_crop \
    --train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --dataloader_num_workers "$workers" \
    --learning_rate 1e-4 \
    --max_train_steps "$STEPS" \
    --mixed_precision bf16 \
    --allow_tf32 \
    --warmup-steps-for-metrics 5 \
    "$@" \
    2>&1 | tee "results/train/raw/$config_id.log"
}

run_case "a100_bf16_online_mode_bs1_workers4" 4 --vae_latent_stat mode
run_case "a100_bf16_latent_cache_mode_bs1_workers4" 4 --latent_cache_dir "$CACHE_DIR"
run_case "a100_bf16_latent_cache_mode_bs1_workers0" 0 --latent_cache_dir "$CACHE_DIR"

"$PYTHON_BIN" scripts/summarize_latent_cache_ablation.py \
  --input \
    results/train/raw/a100_bf16_online_mode_bs1_workers4.csv \
    results/train/raw/a100_bf16_latent_cache_mode_bs1_workers4.csv \
    results/train/raw/a100_bf16_latent_cache_mode_bs1_workers0.csv \
  --baseline-config a100_bf16_online_mode_bs1_workers4 \
  --output-md results/train/tables/latent_cache_summary.md \
  --output-csv results/train/tables/latent_cache_summary.csv
