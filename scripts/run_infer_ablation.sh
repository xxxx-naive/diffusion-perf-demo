#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

default_python="$HOME/miniconda3/envs/diff2/bin/python"
if [[ -x "$default_python" ]]; then
  python_bin="${PYTHON_BIN:-$default_python}"
else
  python_bin="${PYTHON_BIN:-python}"
fi

model_id="$HOME/.cache/modelscope/hub/models/AI-ModelScope/stable-diffusion-v1-5"
prompt="a sharp detailed studio photo of a small robot reading a performance profiling report"
negative_prompt="blurry, low quality, distorted, noisy, low resolution"
height="512"
width="512"
guidance_scale="7.5"
batch_size="1"
dtype="fp16"
device="cuda"
warmup_runs="1"
measure_runs="3"
seed="31000"
run_id="scheduler_steps_$(date +%Y%m%d_%H%M%S)"
csv_path="results/infer/raw/scheduler_ablation.csv"
output_dir="results/infer/images/scheduler_ablation"
experiment_name="scheduler_step_ablation"
extra_args=()

usage() {
  cat <<EOF
Usage: bash scripts/run_infer_ablation.sh [options] [-- extra benchmark args]

Run scheduler / step-reduction ablation for manual SD1.5 inference.
Schedulers: default, ddim, euler, dpmpp.
Steps: 50, 30, 20, 10.

Options:
  --model-id PATH_OR_ID          Model id or local SD1.5 directory.
  --prompt TEXT                  Prompt for generation.
  --negative-prompt TEXT         Negative prompt for generation.
  --height INT                   Image height. Default: 512.
  --width INT                    Image width. Default: 512.
  --guidance-scale FLOAT         CFG scale. Default: 7.5.
  --batch-size INT               Batch size. Default: 1.
  --dtype fp32|fp16|bf16         Dtype. Default: fp16.
  --device cuda[:N]              CUDA device. Default: cuda.
  --warmup-runs INT              Warmup runs per config. Default: 1.
  --measure-runs INT             Measured runs per config. Default: 3.
  --seed INT                     Base seed. Default: 31000.
  --run-id ID                    Run id written to CSV.
  --csv-path PATH                Raw CSV output path.
  --output-dir DIR               Image output directory.
  --python-bin PATH              Python executable. Default: diff2 python if found.
  -h, --help                     Show this help.

Example:
  bash scripts/run_infer_ablation.sh
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-id)
      model_id="$2"
      shift 2
      ;;
    --prompt)
      prompt="$2"
      shift 2
      ;;
    --negative-prompt)
      negative_prompt="$2"
      shift 2
      ;;
    --height)
      height="$2"
      shift 2
      ;;
    --width)
      width="$2"
      shift 2
      ;;
    --guidance-scale)
      guidance_scale="$2"
      shift 2
      ;;
    --batch-size)
      batch_size="$2"
      shift 2
      ;;
    --dtype)
      dtype="$2"
      shift 2
      ;;
    --device)
      device="$2"
      shift 2
      ;;
    --warmup-runs)
      warmup_runs="$2"
      shift 2
      ;;
    --measure-runs)
      measure_runs="$2"
      shift 2
      ;;
    --seed)
      seed="$2"
      shift 2
      ;;
    --run-id)
      run_id="$2"
      shift 2
      ;;
    --csv-path)
      csv_path="$2"
      shift 2
      ;;
    --output-dir)
      output_dir="$2"
      shift 2
      ;;
    --python-bin)
      python_bin="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      extra_args+=("$@")
      break
      ;;
    *)
      echo "Unknown argument: $1" >&2
      echo "Run bash scripts/run_infer_ablation.sh --help for usage." >&2
      exit 2
      ;;
  esac
done

if [[ ! -x "$python_bin" ]] && ! command -v "$python_bin" >/dev/null 2>&1; then
  echo "Error: Python executable not found: $python_bin" >&2
  echo "Activate conda env diff2 or pass --python-bin /path/to/python." >&2
  exit 127
fi

cd "$repo_root"
mkdir -p "$(dirname "$csv_path")" "$output_dir"

schedulers=(default ddim euler dpmpp)
steps_list=(50 30 20 10)

echo "Scheduler ablation run id: $run_id"
echo "CSV path: $csv_path"
echo "Image output dir: $output_dir"

config_index=0
for scheduler in "${schedulers[@]}"; do
  for steps in "${steps_list[@]}"; do
    config_id="${scheduler}_steps_${steps}"
    config_seed=$((seed + config_index * 100))
    echo
    echo "[$((config_index + 1))/16] $config_id"
    "$python_bin" src/diffperf/infer/benchmark_manual_sd15.py \
      --model-id "$model_id" \
      --prompt "$prompt" \
      --negative-prompt "$negative_prompt" \
      --height "$height" \
      --width "$width" \
      --num-inference-steps "$steps" \
      --guidance-scale "$guidance_scale" \
      --batch-size "$batch_size" \
      --dtype "$dtype" \
      --device "$device" \
      --scheduler "$scheduler" \
      --warmup-runs "$warmup_runs" \
      --measure-runs "$measure_runs" \
      --seed "$config_seed" \
      --output-dir "$output_dir" \
      --csv-path "$csv_path" \
      --experiment-name "$experiment_name" \
      --ablation-run-id "$run_id" \
      --ablation-case "$config_id" \
      --config-id "$config_id" \
      "${extra_args[@]}"
    config_index=$((config_index + 1))
  done
done

echo
echo "Scheduler ablation complete."
echo "Raw CSV: $csv_path"
