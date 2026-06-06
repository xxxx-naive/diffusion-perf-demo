#!/usr/bin/env python
"""Run A100-first LoRA training ablations."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from diffperf.env import DEFAULT_MODEL_ID
from diffperf.metrics import write_json


TRAIN_SCRIPT = Path("third_party/diffusers_examples/train_text_to_image_lora_profiled.py")


@dataclass(frozen=True)
class TrainCase:
    config_id: str
    precision: str
    batch_size: int
    grad_accum: int
    workers: int
    gradient_checkpointing: bool = False
    cuda_visible_devices: str = "0"
    num_processes: int = 1


SINGLE_A100_CASES = [
    TrainCase("a100_bf16_bs1_workers4", "bf16", 1, 1, 4),
    TrainCase("a100_bf16_bs2_workers4", "bf16", 2, 1, 4),
    TrainCase("a100_bf16_bs1_ckpt", "bf16", 1, 1, 4, gradient_checkpointing=True),
    TrainCase("a100_bf16_bs1_grad_accum4", "bf16", 1, 4, 4),
    TrainCase("a100_bf16_bs1_workers0", "bf16", 1, 1, 0),
    TrainCase("a100_fp16_bs1_workers4", "fp16", 1, 1, 4),
]

A100_DDP_CASE = TrainCase("ddp_2xa100_bf16_bs1_each", "bf16", 1, 1, 4, cuda_visible_devices="0,1", num_processes=2)
RTX8000_CASES = [
    TrainCase("rtx8000_fp16_bs1_workers4", "fp16", 1, 1, 4, cuda_visible_devices="2"),
    TrainCase("ddp_2xrtx8000_fp16_bs1_each", "fp16", 1, 1, 4, cuda_visible_devices="2,3", num_processes=2),
    TrainCase("ddp_4xrtx8000_fp16_bs1_each", "fp16", 1, 1, 4, cuda_visible_devices="2,3,4,5", num_processes=4),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run A100-first LoRA training ablations.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--python-bin",
        default=str(Path.home() / "miniconda3/envs/diff2/bin/python"),
        help="Python executable from the diff2 environment.",
    )
    parser.add_argument("--train-data-dir", default="data/crello_lora/pilot/train")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/lora"))
    parser.add_argument("--raw-dir", type=Path, default=Path("results/train/raw"))
    parser.add_argument("--calibration-dir", type=Path, default=Path("results/train/calibration"))
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--steps", type=int, default=0, help="Override ablation steps; 0 means calibrate.")
    parser.add_argument("--calibration-steps", type=int, default=50)
    parser.add_argument("--target-hours", type=float, default=2.5)
    parser.add_argument("--short-steps", type=int, default=80)
    parser.add_argument("--long-steps", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--include-a100-ddp", action="store_true")
    parser.add_argument("--include-rtx8000-optional", action="store_true")
    parser.add_argument(
        "--allow-nccl-ib",
        action="store_true",
        help=(
            "Do not set NCCL_IB_DISABLE=1 for multi-process single-node DDP. "
            "The default avoids local RoCE/IB stack failures on this lab machine."
        ),
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        help="Run only these config IDs. Useful for resuming failed or optional cases.",
    )
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_mean_step_time(metrics_csv: Path) -> float | None:
    if not metrics_csv.exists():
        return None
    values = []
    with metrics_csv.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                values.append(float(row["step_time_s"]))
            except (KeyError, ValueError):
                pass
    return sum(values) / len(values) if values else None


def build_command(args: argparse.Namespace, case: TrainCase, steps: int) -> tuple[list[str], dict[str, str]]:
    output_dir = args.output_root / case.config_id
    metrics_csv = args.raw_dir / f"{case.config_id}.csv"
    env_json = args.raw_dir / f"{case.config_id}_env.json"
    command = [
        args.python_bin,
        "-m",
        "accelerate.commands.launch",
        "--num_processes",
        str(case.num_processes),
    ]
    if case.num_processes > 1:
        command.extend(["--multi_gpu"])
    command.extend(
        [
            str(TRAIN_SCRIPT),
            "--pretrained_model_name_or_path",
            str(Path(args.model_id).expanduser()),
            "--train_data_dir",
            args.train_data_dir,
            "--output_dir",
            str(output_dir),
            "--config-id",
            case.config_id,
            "--metrics-csv",
            str(metrics_csv),
            "--env-json",
            str(env_json),
            "--resolution",
            str(args.resolution),
            "--train_batch_size",
            str(case.batch_size),
            "--gradient_accumulation_steps",
            str(case.grad_accum),
            "--dataloader_num_workers",
            str(case.workers),
            "--learning_rate",
            str(args.learning_rate),
            "--max_train_steps",
            str(steps),
            "--mixed_precision",
            case.precision,
            "--allow_tf32",
            "--warmup-steps-for-metrics",
            "1",
        ]
    )
    if case.gradient_checkpointing:
        command.append("--gradient_checkpointing")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = case.cuda_visible_devices
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    if case.num_processes > 1 and not args.allow_nccl_ib:
        env.setdefault("NCCL_IB_DISABLE", "1")
    return command, env


def run_case(args: argparse.Namespace, case: TrainCase, steps: int) -> int:
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    command, env = build_command(args, case, steps)
    log_path = args.raw_dir / f"{case.config_id}.log"
    print(f"\n== {case.config_id} ==")
    print(f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} {shlex.join(command)}")
    if args.dry_run:
        return 0
    with log_path.open("w", encoding="utf-8") as log_handle:
        completed = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    print(f"log: {log_path}")
    return completed.returncode


def decide_steps(args: argparse.Namespace) -> int:
    if args.steps > 0:
        return args.steps
    calibration_case = TrainCase("a100_bf16_calibration_bs1_workers4", "bf16", 1, 1, 4)
    if run_case(args, calibration_case, args.calibration_steps) != 0:
        raise SystemExit("Calibration failed; inspect results/train/raw/a100_bf16_calibration_bs1_workers4.log")
    mean_step = read_mean_step_time(args.raw_dir / f"{calibration_case.config_id}.csv")
    if mean_step is None:
        raise SystemExit("Calibration metrics were not written; cannot choose ablation steps.")
    planned_cases = len(SINGLE_A100_CASES)
    if args.include_a100_ddp:
        planned_cases += 1
    if args.include_rtx8000_optional:
        planned_cases += len(RTX8000_CASES)
    estimated_long_s = planned_cases * args.long_steps * mean_step
    chosen = args.long_steps if estimated_long_s <= args.target_hours * 3600 else args.short_steps
    args.calibration_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": args.run_id,
        "mean_step_time_s": mean_step,
        "planned_cases": planned_cases,
        "estimated_long_s": estimated_long_s,
        "target_hours": args.target_hours,
        "chosen_steps": chosen,
    }
    write_json(args.calibration_dir / f"{args.run_id}.json", payload)
    print(json.dumps(payload, indent=2))
    return chosen


def main() -> int:
    args = parse_args()
    steps = decide_steps(args)
    cases = list(SINGLE_A100_CASES)
    if args.include_a100_ddp:
        cases.append(A100_DDP_CASE)
    if args.include_rtx8000_optional:
        cases.extend(RTX8000_CASES)
    if args.cases:
        by_id = {case.config_id: case for case in [*SINGLE_A100_CASES, A100_DDP_CASE, *RTX8000_CASES]}
        missing = [case_id for case_id in args.cases if case_id not in by_id]
        if missing:
            raise SystemExit(f"Unknown case id(s): {', '.join(missing)}")
        cases = [by_id[case_id] for case_id in args.cases]

    failures = 0
    for case in cases:
        returncode = run_case(args, case, steps)
        if returncode != 0:
            failures += 1
            print(f"case failed: {case.config_id} exit={returncode}", file=sys.stderr)
            if not args.continue_on_error:
                return returncode
    if failures:
        return 1
    print("\nAblation complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
