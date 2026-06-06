#!/usr/bin/env bash
set -euo pipefail

python scripts/run_train_lora_ablation.py \
  --include-a100-ddp \
  "$@"
