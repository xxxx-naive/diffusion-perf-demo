#!/usr/bin/env python
"""Run small torch.distributed diagnostics and save logs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_SCRIPT = Path("scripts/ddp_smoke.py")


@dataclass(frozen=True)
class DiagnosticCase:
    case_id: str
    backend: str
    env: dict[str, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DDP/NCCL smoke diagnostics and save raw logs.")
    parser.add_argument(
        "--python-bin",
        default=str(Path.home() / "miniconda3/envs/diff2/bin/python"),
        help="Python executable from the diff2 environment.",
    )
    parser.add_argument("--cuda-visible-devices", default="0,1")
    parser.add_argument("--num-processes", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("results/train/ddp_debug"))
    parser.add_argument("--timeout-s", type=float, default=90.0)
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=("gloo_cpu", "nccl_default", "nccl_ib_disabled"),
        default=("gloo_cpu", "nccl_default", "nccl_ib_disabled"),
    )
    return parser.parse_args()


def build_cases() -> dict[str, DiagnosticCase]:
    debug_env = {
        "NCCL_DEBUG": "INFO",
        "NCCL_DEBUG_SUBSYS": "INIT,COLL,ENV",
        "TORCH_DISTRIBUTED_DEBUG": "DETAIL",
    }
    return {
        "gloo_cpu": DiagnosticCase("gloo_cpu", "gloo", {}),
        "nccl_default": DiagnosticCase("nccl_default", "nccl", debug_env),
        "nccl_ib_disabled": DiagnosticCase(
            "nccl_ib_disabled",
            "nccl",
            {**debug_env, "NCCL_IB_DISABLE": "1"},
        ),
    }


def run_case(args: argparse.Namespace, case: DiagnosticCase) -> dict[str, object]:
    command = [
        args.python_bin,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        str(args.num_processes),
        "--standalone",
        str(SMOKE_SCRIPT),
        "--backend",
        case.backend,
    ]
    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    if case.backend == "nccl":
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    env.update(case.env)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / f"{args.run_id}_{case.case_id}.log"
    started = perf_counter()
    timed_out = False
    with log_path.open("w", encoding="utf-8") as log_handle:
        try:
            completed = subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                timeout=args.timeout_s,
                check=False,
            )
            returncode = completed.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            returncode = 124
            log_handle.write(f"\nTimed out after {args.timeout_s:.1f}s\n")
    elapsed_s = perf_counter() - started
    return {
        "case_id": case.case_id,
        "backend": case.backend,
        "returncode": returncode,
        "status": "timeout" if timed_out else ("pass" if returncode == 0 else "fail"),
        "elapsed_s": elapsed_s,
        "log_path": str(log_path),
        "env_overrides": case.env,
        "cuda_visible_devices": args.cuda_visible_devices if case.backend == "nccl" else "NA",
    }


def main() -> int:
    args = parse_args()
    cases = build_cases()
    results = [run_case(args, cases[case_id]) for case_id in args.cases]
    summary = {
        "run_id": args.run_id,
        "num_processes": args.num_processes,
        "python_bin": args.python_bin,
        "cases": results,
    }
    summary_path = args.output_dir / f"{args.run_id}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote DDP diagnostic summary: {summary_path}")
    for row in results:
        print(f"{row['case_id']}: {row['status']} returncode={row['returncode']} log={row['log_path']}")
    return 0 if all(row["status"] == "pass" for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
