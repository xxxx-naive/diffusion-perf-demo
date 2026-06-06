#!/usr/bin/env python
"""Profile selected inference ablation cases with Nsight Systems."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from diffperf.env import DEFAULT_MODEL_ID
from diffperf.infer.ablation import CASE_BY_NAME, PROFILE_CASE_NAMES, selected_cases
from diffperf.metrics import write_json


def default_python_bin() -> str:
    candidate = Path.home() / "miniconda3/envs/diff2/bin/python"
    if candidate.exists():
        return str(candidate)
    return sys.executable


def default_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)


def prepend_nsight_paths() -> None:
    nsight_root = Path(os.environ.get("NSIGHT_SYSTEMS_ROOT", str(Path.home() / "nsight-systems-2026.3.1")))
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    for relative in ("target-linux-x64", "host-linux-x64"):
        candidate = nsight_root / relative
        if candidate.exists() and str(candidate) not in path_parts:
            path_parts.insert(0, str(candidate))
    os.environ["PATH"] = os.pathsep.join(path_parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Nsight Systems profiles for selected manual SD1.5 ablation cases."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--prompt",
        default="a sharp detailed studio photo of a small robot reading a performance profiling report",
    )
    parser.add_argument(
        "--negative-prompt",
        default="blurry, low quality, distorted, noisy, low resolution",
    )
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=30,
        help="Trace step count. Keep smaller than the main ablation to control report size.",
    )
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--scheduler", choices=("default", "ddim", "euler", "dpmpp"), default="default")
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--measure-runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=21000)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=sorted(CASE_BY_NAME),
        default=list(PROFILE_CASE_NAMES),
        help="Cases to profile with nsys.",
    )
    parser.add_argument(
        "--include-xformers",
        action="store_true",
        help="Append xformers case if xformers is installed.",
    )
    parser.add_argument(
        "--fail-on-unavailable",
        action="store_true",
        help="Fail instead of skipping unavailable optional cases such as xformers.",
    )
    parser.add_argument("--run-id", default=default_run_id())
    parser.add_argument("--experiment-name", default="manual_sd15_infer_ablation_nsys")
    parser.add_argument(
        "--trace",
        default="cuda,nvtx,cudnn,cublas,osrt",
        help="Nsight Systems trace domains.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("traces/infer/nsys/ablation"),
        help="Directory for .nsys-rep and nsys stats text files.",
    )
    parser.add_argument(
        "--image-output-dir",
        type=Path,
        default=Path("results/infer/images/ablation_nsys"),
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("results/infer/raw/manual_sd15_ablation_nsys.csv"),
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("results/infer/analysis/ablation_nsys_manifests"),
    )
    parser.add_argument("--python-bin", default=default_python_bin())
    parser.add_argument(
        "--skip-stats",
        action="store_true",
        help="Only generate .nsys-rep; do not run nsys stats.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print nsys commands without running them.",
    )
    return parser.parse_args()


def common_benchmark_args(args: argparse.Namespace) -> list[str]:
    return [
        "--model-id",
        str(Path(args.model_id).expanduser()),
        "--prompt",
        args.prompt,
        "--negative-prompt",
        args.negative_prompt,
        "--height",
        str(args.height),
        "--width",
        str(args.width),
        "--num-inference-steps",
        str(args.num_inference_steps),
        "--guidance-scale",
        str(args.guidance_scale),
        "--batch-size",
        str(args.batch_size),
        "--dtype",
        args.dtype,
        "--device",
        args.device,
        "--scheduler",
        args.scheduler,
        "--warmup-runs",
        str(args.warmup_runs),
        "--measure-runs",
        str(args.measure_runs),
        "--output-dir",
        str(args.image_output_dir),
        "--csv-path",
        str(args.csv_path),
        "--experiment-name",
        args.experiment_name,
        "--ablation-run-id",
        args.run_id,
    ]


def build_benchmark_args(args: argparse.Namespace, case_name: str, case_args: tuple[str, ...], index: int) -> list[str]:
    benchmark_script = REPO_ROOT / "src/diffperf/infer/benchmark_manual_sd15.py"
    return [
        str(benchmark_script),
        *common_benchmark_args(args),
        "--seed",
        str(args.seed + index * 1000),
        "--ablation-case",
        case_name,
        "--config-id",
        case_name,
        *case_args,
    ]


def run_stats(report_path: Path, stats_path: Path) -> int:
    command = ["nsys", "stats", str(report_path)]
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    stats_path.write_text(completed.stdout, encoding="utf-8")
    print(f"Wrote nsys stats: {stats_path}")
    return completed.returncode


def main() -> int:
    configure_stdout()
    args = parse_args()
    prepend_nsight_paths()
    if shutil.which("nsys") is None:
        print(
            "Error: nsys was not found. Set NSIGHT_SYSTEMS_ROOT or add nsys to PATH.",
            file=sys.stderr,
        )
        return 127

    cases = selected_cases(
        suite="quick",
        requested_cases=args.cases,
        include_compile=False,
        include_xformers=args.include_xformers,
        skip_unavailable=not args.fail_on_unavailable,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.image_output_dir.mkdir(parents=True, exist_ok=True)
    args.csv_path.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "run_id": args.run_id,
        "trace": args.trace,
        "csv_path": str(args.csv_path),
        "output_dir": str(args.output_dir),
        "cases": [],
        "dry_run": args.dry_run,
    }

    for index, case in enumerate(cases):
        output_prefix = args.output_dir / f"{args.run_id}_{case.name}"
        report_path = output_prefix.with_suffix(".nsys-rep")
        stats_path = args.output_dir / f"{args.run_id}_{case.name}_stats.txt"
        benchmark_args = build_benchmark_args(args, case.name, case.extra_args, index)
        command = [
            "nsys",
            "profile",
            "-t",
            args.trace,
            "--capture-range=none",
            "--force-overwrite=true",
            "-o",
            str(output_prefix),
            args.python_bin,
            *benchmark_args,
        ]
        print()
        print(f"[{index + 1}/{len(cases)}] {case.name}")
        print(shlex.join(command))
        record: dict[str, Any] = {
            "case": case.name,
            "description": case.description,
            "command": command,
            "report_path": str(report_path),
            "stats_path": str(stats_path),
            "returncode": None,
            "stats_returncode": None,
        }
        manifest["cases"].append(record)

        if args.dry_run:
            continue

        completed = subprocess.run(command, cwd=REPO_ROOT, check=False)
        record["returncode"] = completed.returncode
        if completed.returncode != 0:
            write_json(args.manifest_dir / f"{args.run_id}.json", manifest)
            return completed.returncode

        if not args.skip_stats:
            record["stats_returncode"] = run_stats(report_path, stats_path)
        write_json(args.manifest_dir / f"{args.run_id}.json", manifest)

    write_json(args.manifest_dir / f"{args.run_id}.json", manifest)
    print()
    print(f"Nsight manifest: {args.manifest_dir / f'{args.run_id}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
