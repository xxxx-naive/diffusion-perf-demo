#!/usr/bin/env python
"""Print and optionally save a diffusion benchmark environment snapshot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from diffperf.env import DEFAULT_MODEL_ID, collect_environment, format_environment_text
from diffperf.metrics import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print Python, torch, CUDA, GPU, package, and nsys information."
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help="Model id or local model path recorded in the environment snapshot.",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        help="Dtype to record for the planned run, such as fp32, fp16, or bf16.",
    )
    parser.add_argument(
        "--resolution",
        default=None,
        help="Resolution to record for the planned run, such as 512x512.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size to record for the planned run.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Diffusion steps to record for the planned run.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/env/env_check.json"),
        help="JSON output path for the environment snapshot.",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Print the environment only; do not write JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    env = collect_environment(
        model_id=args.model_id,
        dtype=args.dtype,
        resolution=args.resolution,
        batch_size=args.batch_size,
        steps=args.steps,
    )

    print(format_environment_text(env))

    if not args.no_write:
        output_path = write_json(args.output, env)
        print(f"Saved environment snapshot to {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
