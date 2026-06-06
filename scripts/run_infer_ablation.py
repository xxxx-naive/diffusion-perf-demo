#!/usr/bin/env python
"""Run one-factor-at-a-time manual SD1.5 inference ablations."""

from __future__ import annotations

import argparse
from datetime import datetime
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
from diffperf.infer.ablation import CASE_BY_NAME, selected_cases
from diffperf.metrics import write_json


SUITE_CHOICES = ("quick", "core", "compile", "all")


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one-factor ablations for manual SD1.5 inference. The default "
            "core suite is sized for roughly a 10-15 minute A100 run."
        )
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
        default=150,
        help="Default 150 steps makes the core suite roughly 10-15 minutes on this A100 server.",
    )
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--scheduler", choices=("default", "ddim", "euler", "dpmpp"), default="default")
    parser.add_argument("--warmup-runs", type=int, default=2)
    parser.add_argument("--measure-runs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=11000)
    parser.add_argument(
        "--suite",
        choices=SUITE_CHOICES,
        default="core",
        help="quick is a smoke suite; core is stable one-factor ablation; compile isolates torch.compile.",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=sorted(CASE_BY_NAME),
        help="Explicit case list. Overrides --suite.",
    )
    parser.add_argument(
        "--include-compile",
        action="store_true",
        help="Append compile_unet and compile_vae cases to the selected suite.",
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
    parser.add_argument("--experiment-name", default="manual_sd15_infer_ablation")
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("results/infer/raw/manual_sd15_ablation.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/infer/images/ablation"),
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("results/infer/analysis/ablation_manifests"),
    )
    parser.add_argument("--python-bin", default=default_python_bin())
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without running them.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue with later cases if one case exits non-zero.",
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
        str(args.output_dir),
        "--csv-path",
        str(args.csv_path),
        "--experiment-name",
        args.experiment_name,
        "--ablation-run-id",
        args.run_id,
    ]


def build_command(args: argparse.Namespace, case_name: str, case_args: tuple[str, ...], index: int) -> list[str]:
    benchmark_script = REPO_ROOT / "src/diffperf/infer/benchmark_manual_sd15.py"
    case_seed = args.seed + index * 1000
    return [
        args.python_bin,
        str(benchmark_script),
        *common_benchmark_args(args),
        "--seed",
        str(case_seed),
        "--ablation-case",
        case_name,
        "--config-id",
        case_name,
        *case_args,
    ]


def print_case_plan(cases: list[Any], args: argparse.Namespace) -> None:
    print(f"Ablation run id: {args.run_id}")
    print(f"CSV path: {args.csv_path}")
    print(f"Cases ({len(cases)}):")
    for case in cases:
        print(f"  - {case.name}: {case.description}")


def main() -> int:
    configure_stdout()
    args = parse_args()
    cases = selected_cases(
        suite=args.suite,
        requested_cases=args.cases,
        include_compile=args.include_compile,
        include_xformers=args.include_xformers,
        skip_unavailable=not args.fail_on_unavailable,
    )

    args.csv_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)

    print_case_plan(cases, args)

    manifest: dict[str, Any] = {
        "run_id": args.run_id,
        "suite": args.suite,
        "csv_path": str(args.csv_path),
        "output_dir": str(args.output_dir),
        "num_inference_steps": args.num_inference_steps,
        "warmup_runs": args.warmup_runs,
        "measure_runs": args.measure_runs,
        "seed": args.seed,
        "cases": [],
        "dry_run": args.dry_run,
    }

    failures = 0
    for index, case in enumerate(cases):
        command = build_command(args, case.name, case.extra_args, index)
        command_text = shlex.join(command)
        print()
        print(f"[{index + 1}/{len(cases)}] {case.name}")
        print(command_text)
        record: dict[str, Any] = {
            "case": case.name,
            "description": case.description,
            "command": command,
            "returncode": None,
        }
        manifest["cases"].append(record)
        if args.dry_run:
            continue

        completed = subprocess.run(command, cwd=REPO_ROOT, check=False)
        record["returncode"] = completed.returncode
        write_json(args.manifest_dir / f"{args.run_id}.json", manifest)
        if completed.returncode != 0:
            failures += 1
            if not args.continue_on_error:
                print(f"Case failed: {case.name} exit={completed.returncode}", file=sys.stderr)
                return completed.returncode

    write_json(args.manifest_dir / f"{args.run_id}.json", manifest)
    if failures:
        print(f"Completed with {failures} failed case(s).", file=sys.stderr)
        return 1
    print()
    print(f"Ablation raw CSV: {args.csv_path}")
    print(f"Manifest: {args.manifest_dir / f'{args.run_id}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
