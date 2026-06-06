#!/usr/bin/env python
"""Measure imagefolder DataLoader input-pipeline latency for LoRA training."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import CLIPTokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
TRAIN_SCRIPT = REPO_ROOT / "third_party/diffusers_examples/train_text_to_image_lora_profiled.py"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from diffperf.env import DEFAULT_MODEL_ID, collect_environment
from diffperf.metrics import write_json


def load_train_module() -> Any:
    spec = importlib.util.spec_from_file_location("diffperf_lora_train_profiled", TRAIN_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {TRAIN_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile DataLoader latency for Crello LoRA imagefolder data.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--train-data-dir", type=Path, default=Path("data/crello_lora/pilot/train"))
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, nargs="+", default=[0, 4])
    parser.add_argument("--warmup-batches", type=int, default=10)
    parser.add_argument("--measure-batches", type=int, default=100)
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--persistent-workers", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--center-crop", action="store_true")
    parser.add_argument("--random-flip", action="store_true")
    parser.add_argument("--image-interpolation-mode", default="lanczos")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--move-to-device", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--non-blocking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-csv", type=Path, default=Path("results/train/input_pipeline/dataloader_probe_raw.csv"))
    parser.add_argument("--summary-json", type=Path, default=Path("results/train/input_pipeline/dataloader_probe_summary.json"))
    parser.add_argument("--env-json", type=Path, default=Path("results/train/input_pipeline/dataloader_probe_env.json"))
    return parser.parse_args()


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device, non_blocking: bool) -> None:
    for key, value in batch.items():
        if torch.is_tensor(value):
            batch[key] = value.to(device=device, non_blocking=non_blocking)


def sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def percentile(values: list[float], pct: float) -> float | str:
    if not values:
        return "NA"
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[index]


def summarize(values: list[float]) -> dict[str, float | str]:
    if not values:
        return {
            "count": 0,
            "mean_s": "NA",
            "median_s": "NA",
            "p90_s": "NA",
            "p99_s": "NA",
            "std_s": "NA",
            "batches_s": "NA",
        }
    mean_s = statistics.fmean(values)
    return {
        "count": len(values),
        "mean_s": mean_s,
        "median_s": statistics.median(values),
        "p90_s": percentile(values, 90),
        "p99_s": percentile(values, 99),
        "std_s": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "batches_s": 1.0 / mean_s if mean_s > 0 else "NA",
    }


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_worker_case(args: argparse.Namespace, module: Any, workers: int, device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tokenizer = CLIPTokenizer.from_pretrained(Path(args.model_id).expanduser(), subfolder="tokenizer")
    dataset = module.ImageFolderCaptionDataset(
        args.train_data_dir,
        tokenizer=tokenizer,
        resolution=args.resolution,
        center_crop=args.center_crop,
        random_flip=args.random_flip,
        interpolation=args.image_interpolation_mode,
    )
    loader = DataLoader(
        dataset,
        shuffle=args.shuffle,
        collate_fn=module.collate_fn,
        batch_size=args.batch_size,
        num_workers=workers,
        pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers if workers > 0 else False,
    )
    iterator = iter(loader)
    raw_rows: list[dict[str, Any]] = []
    measured: list[float] = []
    total_batches = args.warmup_batches + args.measure_batches
    for batch_index in range(total_batches):
        started = perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        if args.move_to_device:
            move_batch_to_device(batch, device, args.non_blocking)
        sync_if_cuda(device)
        elapsed_s = perf_counter() - started
        phase = "warmup" if batch_index < args.warmup_batches else "measure"
        if phase == "measure":
            measured.append(elapsed_s)
        raw_rows.append(
            {
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                "config_id": f"workers{workers}",
                "phase": phase,
                "batch_index": batch_index,
                "elapsed_s": elapsed_s,
                "num_workers": workers,
                "batch_size": args.batch_size,
                "resolution": args.resolution,
                "pin_memory": args.pin_memory,
                "persistent_workers": args.persistent_workers if workers > 0 else False,
                "move_to_device": args.move_to_device,
                "device": str(device),
                "dataset": str(args.train_data_dir),
            }
        )
    summary = {
        "config_id": f"workers{workers}",
        "num_workers": workers,
        "num_examples": len(dataset),
        **summarize(measured),
    }
    return raw_rows, summary


def main() -> int:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is False.")
    device = torch.device(args.device)
    module = load_train_module()

    env = collect_environment(
        model_id=args.model_id,
        dtype="NA",
        resolution=f"{args.resolution}x{args.resolution}",
        batch_size=args.batch_size,
        steps=args.measure_batches,
    )
    write_json(args.env_json, env)

    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for workers in args.num_workers:
        rows, summary = run_worker_case(args, module, workers, device)
        all_rows.extend(rows)
        summaries.append(summary)
        print(
            f"workers={workers}: mean={summary['mean_s']}s "
            f"median={summary['median_s']}s batches/s={summary['batches_s']}"
        )

    write_rows(args.output_csv, all_rows)
    write_json(
        args.summary_json,
        {
            "args": vars(args),
            "summaries": summaries,
            "raw_csv": str(args.output_csv),
        },
    )
    print(f"Wrote raw DataLoader probe CSV: {args.output_csv}")
    print(f"Wrote DataLoader probe summary: {args.summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
