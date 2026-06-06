#!/usr/bin/env python
"""Summarize LoRA training metrics CSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate LoRA training metrics into Markdown and CSV tables.")
    parser.add_argument("--input-dir", type=Path, default=Path("results/train/raw"))
    parser.add_argument("--input", type=Path, nargs="*", help="Explicit metrics CSV files.")
    parser.add_argument("--output-md", type=Path, default=Path("results/train/tables/train_summary.md"))
    parser.add_argument("--output-csv", type=Path, default=Path("results/train/tables/train_summary.csv"))
    parser.add_argument(
        "--baseline-config",
        default="",
        help="Optional config_id used to compute speedup and DDP scaling efficiency.",
    )
    return parser.parse_args()


def discover_inputs(args: argparse.Namespace) -> list[Path]:
    if args.input:
        return list(args.input)
    return sorted(args.input_dir.glob("*.csv"))


def read_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                row["_source_csv"] = str(path)
                rows.append(row)
    return rows


def to_float(value: str | None) -> float | None:
    if value is None or value == "" or value == "NA":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def values(rows: list[dict[str, str]], field: str) -> list[float]:
    result = []
    for row in rows:
        value = to_float(row.get(field))
        if value is not None:
            result.append(value)
    return result


def first(rows: list[dict[str, str]], field: str) -> str:
    for row in rows:
        value = row.get(field, "")
        if value:
            return value
    return "NA"


def mean_or_na(items: list[float]) -> float | str:
    return statistics.fmean(items) if items else "NA"


def max_or_na(items: list[float]) -> float | str:
    return max(items) if items else "NA"


def summarize(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row.get("config_id") or "unknown", []).append(row)
    summaries = []
    for config_id, config_rows in grouped.items():
        rank0_rows = [row for row in config_rows if row.get("rank", "0") == "0"] or config_rows
        step_times = values(rank0_rows, "step_time_s")
        samples_s = values(rank0_rows, "samples_s_global")
        it_s = values(rank0_rows, "it_s")
        peaks = values(config_rows, "peak_memory_gb")
        losses = values(rank0_rows, "loss")
        world_size = max(values(config_rows, "world_size") or [1.0])
        summary = {
            "config_id": config_id,
            "gpu": first(config_rows, "gpu"),
            "precision": first(config_rows, "precision"),
            "batch_size": first(config_rows, "batch_size"),
            "grad_accum": first(config_rows, "grad_accum"),
            "gradient_checkpointing": first(config_rows, "gradient_checkpointing"),
            "num_workers": first(config_rows, "num_workers"),
            "world_size": int(world_size),
            "max_train_steps": first(config_rows, "max_train_steps"),
            "measured_steps_rank0": len(step_times),
            "mean_step_time_s": mean_or_na(step_times),
            "it_s": mean_or_na(it_s),
            "samples_s_global": mean_or_na(samples_s),
            "peak_memory_gb": max_or_na(peaks),
            "mean_loss": mean_or_na(losses),
            "source_csvs": ";".join(sorted({row["_source_csv"] for row in config_rows})),
        }
        summaries.append(summary)
    return sorted(summaries, key=lambda row: row["config_id"])


def add_baseline_ratios(summaries: list[dict[str, Any]], baseline_config: str) -> None:
    baseline = next((row for row in summaries if row["config_id"] == baseline_config), None)
    baseline_samples = baseline.get("samples_s_global") if baseline else None
    if not isinstance(baseline_samples, float) or baseline_samples <= 0:
        for row in summaries:
            row["speedup_vs_baseline"] = "NA"
            row["scaling_efficiency"] = "NA"
        return
    baseline_world = baseline.get("world_size", 1) if baseline else 1
    for row in summaries:
        current = row.get("samples_s_global")
        if isinstance(current, float):
            row["speedup_vs_baseline"] = current / baseline_samples
            world = row.get("world_size", 1)
            row["scaling_efficiency"] = (current / baseline_samples) / (world / baseline_world)
        else:
            row["speedup_vs_baseline"] = "NA"
            row["scaling_efficiency"] = "NA"


def fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "config_id",
        "gpu",
        "precision",
        "batch_size",
        "grad_accum",
        "gradient_checkpointing",
        "num_workers",
        "world_size",
        "max_train_steps",
        "measured_steps_rank0",
        "mean_step_time_s",
        "it_s",
        "samples_s_global",
        "peak_memory_gb",
        "mean_loss",
        "speedup_vs_baseline",
        "scaling_efficiency",
        "source_csvs",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow({field: row.get(field, "NA") for field in fields})


def write_markdown(path: Path, summaries: list[dict[str, Any]], baseline_config: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# LoRA Training Summary",
        "",
        f"Baseline config for ratios: `{baseline_config or 'NA'}`",
        "",
        "| config_id | gpu | precision | bs | grad_accum | ckpt | workers | world | step_time_s | it/s | samples/s | peak_mem_gb | speedup | scaling_eff |",
        "| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["config_id"]),
                    str(row["gpu"]),
                    str(row["precision"]),
                    str(row["batch_size"]),
                    str(row["grad_accum"]),
                    str(row["gradient_checkpointing"]),
                    str(row["num_workers"]),
                    str(row["world_size"]),
                    fmt(row["mean_step_time_s"]),
                    fmt(row["it_s"]),
                    fmt(row["samples_s_global"]),
                    fmt(row["peak_memory_gb"]),
                    fmt(row["speedup_vs_baseline"]),
                    fmt(row["scaling_efficiency"]),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    paths = discover_inputs(args)
    if not paths:
        raise SystemExit(f"No CSV files found in {args.input_dir}")
    rows = read_rows(paths)
    if not rows:
        raise SystemExit("No metric rows found.")
    summaries = summarize(rows)
    add_baseline_ratios(summaries, args.baseline_config)
    write_csv(args.output_csv, summaries)
    write_markdown(args.output_md, summaries, args.baseline_config)
    print(f"Wrote CSV summary: {args.output_csv}")
    print(f"Wrote Markdown summary: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
