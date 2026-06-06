#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

nsight_root="${NSIGHT_SYSTEMS_ROOT:-$HOME/nsight-systems-2026.3.1}"
if [[ -x "$nsight_root/target-linux-x64/nsys" ]]; then
  export PATH="$nsight_root/target-linux-x64:$PATH"
fi
if [[ -x "$nsight_root/host-linux-x64/nsys-ui" ]]; then
  export PATH="$nsight_root/host-linux-x64:$PATH"
fi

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
steps="10"
guidance_scale="7.5"
batch_size="1"
dtype="fp16"
device="cuda"
scheduler="default"
warmup_runs="1"
measure_runs="1"
seed="0"
output_dir="results/infer/images"
csv_path="results/infer/raw/manual_sd15_nsys.csv"
output_prefix="traces/infer/nsys/sd15_manual"
cache_prompt_embeds="false"
enable_attention_slicing="false"
enable_vae_slicing="false"
extra_args=()

usage() {
  cat <<EOF
Usage: scripts/run_infer_profile_nsys.sh [options] [-- extra python args]

Profile manual SD1.5 inference with Nsight Systems.

Options:
  --model-id PATH_OR_ID          Model id or local SD1.5 directory.
  --prompt TEXT                  Prompt for generation.
  --negative-prompt TEXT         Negative prompt for generation.
  --height INT                   Image height. Default: 512.
  --width INT                    Image width. Default: 512.
  --num-inference-steps INT      Denoising steps. Default: 10.
  --steps INT                    Alias for --num-inference-steps.
  --guidance-scale FLOAT         CFG scale. Default: 7.5.
  --batch-size INT               Batch size. Default: 1.
  --dtype fp32|fp16|bf16         Dtype. Default: fp16.
  --device cuda[:N]              CUDA device. Default: cuda.
  --scheduler NAME               default, ddim, euler, or dpmpp. Default: default.
  --warmup-runs INT              Warmup runs. Default: 1.
  --measure-runs INT             Measured runs. Default: 1.
  --seed INT                     Base seed. Default: 0.
  --output-dir DIR               Image output directory.
  --csv-path PATH                Raw CSV output path.
  --output-prefix PATH           Nsight output prefix without extension.
  --cache-prompt-embeds          Cache prompt embeddings after warmup.
  --enable-attention-slicing     Enable Diffusers attention slicing.
  --enable-vae-slicing           Enable Diffusers VAE slicing.
  --python-bin PATH              Python executable. Default: diff2 python if found.
  NSIGHT_SYSTEMS_ROOT=DIR         Override Nsight Systems install root.
  -h, --help                     Show this help.

Examples:
  scripts/run_infer_profile_nsys.sh
  scripts/run_infer_profile_nsys.sh --scheduler dpmpp --steps 10
  scripts/run_infer_profile_nsys.sh --output-prefix traces/infer/nsys/sd15_manual_dpmpp -- --cache-prompt-embeds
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
    --num-inference-steps|--steps)
      steps="$2"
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
    --scheduler)
      scheduler="$2"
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
    --output-dir)
      output_dir="$2"
      shift 2
      ;;
    --csv-path)
      csv_path="$2"
      shift 2
      ;;
    --output-prefix)
      output_prefix="$2"
      shift 2
      ;;
    --cache-prompt-embeds)
      cache_prompt_embeds="true"
      shift
      ;;
    --enable-attention-slicing)
      enable_attention_slicing="true"
      shift
      ;;
    --enable-vae-slicing)
      enable_vae_slicing="true"
      shift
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
      echo "Run scripts/run_infer_profile_nsys.sh --help for usage." >&2
      exit 2
      ;;
  esac
done

if ! command -v nsys >/dev/null 2>&1; then
  echo "Error: nsys was not found in PATH." >&2
  echo "Install NVIDIA Nsight Systems or load the server module that provides nsys, then retry." >&2
  echo "You can still run the manual benchmark without nsys:" >&2
  echo "  $python_bin src/diffperf/infer/benchmark_manual_sd15.py --num-inference-steps $steps --device $device" >&2
  exit 127
fi

if [[ ! -x "$python_bin" ]] && ! command -v "$python_bin" >/dev/null 2>&1; then
  echo "Error: Python executable not found: $python_bin" >&2
  echo "Activate conda env diff2 or pass --python-bin /path/to/python." >&2
  exit 127
fi

mkdir -p "$repo_root/traces/infer/nsys" "$repo_root/results/infer/raw" "$repo_root/results/infer/images"

python_args=(
  "src/diffperf/infer/benchmark_manual_sd15.py"
  "--model-id" "$model_id"
  "--prompt" "$prompt"
  "--negative-prompt" "$negative_prompt"
  "--height" "$height"
  "--width" "$width"
  "--num-inference-steps" "$steps"
  "--guidance-scale" "$guidance_scale"
  "--batch-size" "$batch_size"
  "--dtype" "$dtype"
  "--device" "$device"
  "--scheduler" "$scheduler"
  "--warmup-runs" "$warmup_runs"
  "--measure-runs" "$measure_runs"
  "--seed" "$seed"
  "--output-dir" "$output_dir"
  "--csv-path" "$csv_path"
)

if [[ "$cache_prompt_embeds" == "true" ]]; then
  python_args+=("--cache-prompt-embeds")
fi
if [[ "$enable_attention_slicing" == "true" ]]; then
  python_args+=("--enable-attention-slicing")
fi
if [[ "$enable_vae_slicing" == "true" ]]; then
  python_args+=("--enable-vae-slicing")
fi
python_args+=("${extra_args[@]}")

cd "$repo_root"
echo "Writing Nsight Systems report to: ${output_prefix}.nsys-rep"
echo "Tracing: cuda,nvtx,cudnn,cublas,osrt"

nsys profile \
  -t cuda,nvtx,cudnn,cublas,osrt \
  --capture-range=none \
  --force-overwrite=true \
  -o "$output_prefix" \
  "$python_bin" "${python_args[@]}"
