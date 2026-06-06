#!/usr/bin/env python
"""Profile selected inference ablation cases with torch.profiler."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import importlib.util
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


@dataclass(frozen=True)
class ProfileConfig:
    name: str
    description: str
    extra_args: tuple[str, ...] = ()
    scheduler: str | None = None
    steps: int | None = None
    requires_xformers: bool = False


PROFILE_CONFIGS: dict[str, ProfileConfig] = {
    "baseline": ProfileConfig(
        name="baseline",
        description="Default manual SD1.5 profile configuration.",
    ),
    "channels_last": ProfileConfig(
        name="channels_last",
        description="Profile channels_last memory format.",
        extra_args=("--channels-last",),
    ),
    "attention_slicing": ProfileConfig(
        name="attention_slicing",
        description="Profile Diffusers attention slicing.",
        extra_args=("--enable-attention-slicing",),
    ),
    "sdpa": ProfileConfig(
        name="sdpa",
        description="Profile PyTorch SDPA attention processor.",
        extra_args=("--attention-backend", "sdpa"),
    ),
    "dpmpp_steps_20": ProfileConfig(
        name="dpmpp_steps_20",
        description="Profile DPM++ scheduler with 20 denoising steps.",
        scheduler="dpmpp",
        steps=20,
    ),
    "dpmpp_steps_10": ProfileConfig(
        name="dpmpp_steps_10",
        description="Profile DPM++ scheduler with 10 denoising steps.",
        scheduler="dpmpp",
        steps=10,
    ),
    "default_steps_10": ProfileConfig(
        name="default_steps_10",
        description="Profile default scheduler with 10 denoising steps.",
        steps=10,
    ),
    "xformers": ProfileConfig(
        name="xformers",
        description="Profile xformers memory-efficient attention.",
        extra_args=("--attention-backend", "xformers"),
        requires_xformers=True,
    ),
}

DEFAULT_PROFILE_CASES = (
    "baseline",
    "channels_last",
    "attention_slicing",
    "dpmpp_steps_20",
    "dpmpp_steps_10",
)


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


def xformers_available() -> bool:
    return importlib.util.find_spec("xformers") is not None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run torch.profiler traces for selected manual SD1.5 inference "
            "configurations. Use these traces for bottleneck explanation, not final latency."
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
        default=20,
        help="Default profile step count for cases that do not override steps.",
    )
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--scheduler", choices=("default", "ddim", "euler", "dpmpp"), default="default")
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--measure-runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=31000)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=sorted(PROFILE_CONFIGS),
        default=list(DEFAULT_PROFILE_CASES),
        help="Profile configurations to run.",
    )
    parser.add_argument(
        "--fail-on-unavailable",
        action="store_true",
        help="Fail instead of skipping unavailable optional configs such as xformers.",
    )
    parser.add_argument("--run-id", default=default_run_id())
    parser.add_argument("--experiment-name", default="manual_sd15_infer_ablation_torch_profiler")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("traces/infer/torch_profiler"),
        help="Base directory for torch.profiler trace outputs.",
    )
    parser.add_argument(
        "--image-output-dir",
        type=Path,
        default=Path("results/infer/images/ablation_torch_profiler"),
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("results/infer/raw/manual_sd15_ablation_torch_profiler.csv"),
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("results/infer/analysis/ablation_torch_profiler_manifests"),
    )
    parser.add_argument(
        "--analysis-output-md",
        type=Path,
        default=Path("results/infer/tables/torch_profiler_summary.md"),
    )
    parser.add_argument(
        "--analysis-output-csv",
        type=Path,
        default=Path("results/infer/analysis/torch_profiler_summary.csv"),
    )
    parser.add_argument("--python-bin", default=default_python_bin())
    parser.add_argument(
        "--record-shapes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record tensor input shapes in torch.profiler.",
    )
    parser.add_argument(
        "--profile-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record memory information in torch.profiler.",
    )
    parser.add_argument(
        "--with-stack",
        action="store_true",
        help="Record Python stacks. This can make traces much larger.",
    )
    parser.add_argument("--row-limit", type=int, default=30)
    parser.add_argument("--sort-by", default="self_cuda_time_total")
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Do not run scripts/analyze_torch_profiler.py after trace collection.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without running them.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue with later configs if one config exits non-zero.",
    )
    return parser.parse_args()


def select_configs(args: argparse.Namespace) -> list[ProfileConfig]:
    configs = []
    seen: set[str] = set()
    for name in args.cases:
        if name in seen:
            continue
        config = PROFILE_CONFIGS[name]
        if config.requires_xformers and not xformers_available():
            message = "Profile config 'xformers' was requested, but xformers is not installed."
            if args.fail_on_unavailable:
                raise RuntimeError(message)
            print(f"WARNING: {message} Skipping this config.")
            seen.add(name)
            continue
        configs.append(config)
        seen.add(name)
    return configs


def common_benchmark_args(args: argparse.Namespace, config: ProfileConfig) -> list[str]:
    scheduler = config.scheduler or args.scheduler
    steps = config.steps or args.num_inference_steps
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
        str(steps),
        "--guidance-scale",
        str(args.guidance_scale),
        "--batch-size",
        str(args.batch_size),
        "--dtype",
        args.dtype,
        "--device",
        args.device,
        "--scheduler",
        scheduler,
        "--warmup-runs",
        str(args.warmup_runs),
        "--measure-runs",
        str(args.measure_runs),
        "--output-dir",
        str(args.image_output_dir / args.run_id),
        "--csv-path",
        str(args.csv_path),
        "--experiment-name",
        args.experiment_name,
        "--ablation-run-id",
        args.run_id,
    ]


def build_command(args: argparse.Namespace, config: ProfileConfig, index: int, run_output_dir: Path) -> list[str]:
    benchmark_script = REPO_ROOT / "src/diffperf/infer/benchmark_manual_sd15.py"
    command = [
        args.python_bin,
        str(benchmark_script),
        *common_benchmark_args(args, config),
        "--seed",
        str(args.seed + index * 1000),
        "--ablation-case",
        config.name,
        "--config-id",
        config.name,
        "--torch-profiler",
        "--torch-profiler-dir",
        str(run_output_dir),
        "--torch-profiler-name",
        config.name,
        "--torch-profiler-row-limit",
        str(args.row_limit),
        "--torch-profiler-sort-by",
        args.sort_by,
        *config.extra_args,
    ]
    if args.record_shapes:
        command.append("--torch-profiler-record-shapes")
    if args.profile_memory:
        command.append("--torch-profiler-profile-memory")
    if args.with_stack:
        command.append("--torch-profiler-with-stack")
    return command


def analyze_outputs(args: argparse.Namespace, top_ops_paths: list[Path]) -> int:
    if not top_ops_paths:
        print("No torch.profiler top-op CSV files to analyze.", file=sys.stderr)
        return 1
    script = REPO_ROOT / "scripts/analyze_torch_profiler.py"
    command = [
        args.python_bin,
        str(script),
        "--input",
        *[str(path) for path in top_ops_paths],
        "--output-md",
        str(args.analysis_output_md),
        "--output-csv",
        str(args.analysis_output_csv),
        "--top-k",
        "10",
    ]
    print()
    print("Analyzing torch.profiler top ops")
    print(shlex.join(command))
    completed = subprocess.run(command, cwd=REPO_ROOT, check=False)
    return completed.returncode


def main() -> int:
    configure_stdout()
    args = parse_args()
    configs = select_configs(args)
    run_output_dir = args.output_dir / args.run_id
    run_output_dir.mkdir(parents=True, exist_ok=True)
    args.image_output_dir.mkdir(parents=True, exist_ok=True)
    args.csv_path.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "run_id": args.run_id,
        "output_dir": str(run_output_dir),
        "csv_path": str(args.csv_path),
        "analysis_output_md": str(args.analysis_output_md),
        "analysis_output_csv": str(args.analysis_output_csv),
        "record_shapes": args.record_shapes,
        "profile_memory": args.profile_memory,
        "with_stack": args.with_stack,
        "sort_by": args.sort_by,
        "row_limit": args.row_limit,
        "dry_run": args.dry_run,
        "configs": [],
    }

    print(f"torch.profiler run id: {args.run_id}")
    print(f"Trace directory: {run_output_dir}")
    print("Configs:")
    for config in configs:
        print(f"  - {config.name}: {config.description}")

    failures = 0
    top_ops_paths: list[Path] = []
    for index, config in enumerate(configs):
        command = build_command(args, config, index, run_output_dir)
        trace_path = run_output_dir / f"{config.name}.json"
        table_path = run_output_dir / f"{config.name}_table.txt"
        top_ops_path = run_output_dir / f"{config.name}_top_ops.csv"
        metadata_path = run_output_dir / f"{config.name}_metadata.json"
        print()
        print(f"[{index + 1}/{len(configs)}] {config.name}")
        print(shlex.join(command))
        record: dict[str, Any] = {
            "config": config.name,
            "description": config.description,
            "command": command,
            "trace_path": str(trace_path),
            "table_path": str(table_path),
            "top_ops_path": str(top_ops_path),
            "metadata_path": str(metadata_path),
            "returncode": None,
        }
        manifest["configs"].append(record)
        if args.dry_run:
            continue

        completed = subprocess.run(command, cwd=REPO_ROOT, check=False)
        record["returncode"] = completed.returncode
        write_json(args.manifest_dir / f"{args.run_id}.json", manifest)
        if completed.returncode != 0:
            failures += 1
            if not args.continue_on_error:
                print(f"Config failed: {config.name} exit={completed.returncode}", file=sys.stderr)
                return completed.returncode
            continue
        top_ops_paths.append(top_ops_path)

    analysis_returncode = None
    if not args.dry_run and not args.skip_analysis:
        analysis_returncode = analyze_outputs(args, top_ops_paths)
        manifest["analysis_returncode"] = analysis_returncode
    write_json(args.manifest_dir / f"{args.run_id}.json", manifest)

    if failures:
        print(f"Completed with {failures} failed config(s).", file=sys.stderr)
        return 1
    if analysis_returncode not in (None, 0):
        return int(analysis_returncode)
    print()
    print(f"torch.profiler manifest: {args.manifest_dir / f'{args.run_id}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
