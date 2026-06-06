#!/usr/bin/env python
"""Summarize online-vs-latent-cache LoRA training ablations."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize latent caching ablation CSV files.")
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--baseline-config", default="a100_bf16_online_center_bs1_workers4")
    parser.add_argument("--output-md", type=Path, default=Path("results/train/tables/latent_cache_summary.md"))
    parser.add_argument("--output-csv", type=Path, default=Path("results/train/tables/latent_cache_summary.csv"))
    return parser.parse_args()


def to_float(value: str | None) -> float | None:
    if value is None or value == "" or value == "NA":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def values(rows: list[dict[str, str]], field: str) -> list[float]:
    return [value for row in rows if (value := to_float(row.get(field))) is not None]


def mean_or_na(rows: list[dict[str, str]], field: str) -> float | str:
    vals = values(rows, field)
    return statistics.fmean(vals) if vals else "NA"


def max_or_na(rows: list[dict[str, str]], field: str) -> float | str:
    vals = values(rows, field)
    return max(vals) if vals else "NA"


def first(rows: list[dict[str, str]], field: str) -> str:
    for row in rows:
        value = row.get(field, "")
        if value:
            return value
    return "NA"


def read_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                row["_source_csv"] = str(path)
                rows.append(row)
    return rows


def summarize(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row.get("config_id") or "unknown", []).append(row)
    result: list[dict[str, Any]] = []
    for config_id, group in grouped.items():
        result.append(
            {
                "config_id": config_id,
                "data_mode": first(group, "data_mode"),
                "num_workers": first(group, "num_workers"),
                "batch_size": first(group, "batch_size"),
                "vae_latent_stat": first(group, "vae_latent_stat"),
                "measured_steps": len(group),
                "mean_step_time_s": mean_or_na(group, "step_time_s"),
                "mean_end_to_end_step_time_s": mean_or_na(group, "end_to_end_step_time_s"),
                "samples_s_global": mean_or_na(group, "samples_s_global"),
                "samples_s_global_end_to_end": mean_or_na(group, "samples_s_global_end_to_end"),
                "mean_input_wait_time_s": mean_or_na(group, "input_wait_time_s"),
                "peak_memory_gb": max_or_na(group, "peak_memory_gb"),
                "mean_loss": mean_or_na(group, "loss"),
                "latent_cache_dir": first(group, "latent_cache_dir"),
                "source_csvs": ";".join(sorted({row["_source_csv"] for row in group})),
            }
        )
    return sorted(result, key=lambda row: str(row["config_id"]))


def add_ratios(rows: list[dict[str, Any]], baseline_config: str) -> None:
    baseline = next((row for row in rows if row["config_id"] == baseline_config), None)
    baseline_samples = baseline.get("samples_s_global") if baseline else None
    baseline_e2e = baseline.get("samples_s_global_end_to_end") if baseline else None
    for row in rows:
        current = row.get("samples_s_global")
        current_e2e = row.get("samples_s_global_end_to_end")
        row["speedup_vs_baseline"] = (
            current / baseline_samples
            if isinstance(current, float) and isinstance(baseline_samples, float) and baseline_samples > 0
            else "NA"
        )
        row["speedup_e2e_vs_baseline"] = (
            current_e2e / baseline_e2e
            if isinstance(current_e2e, float) and isinstance(baseline_e2e, float) and baseline_e2e > 0
            else "NA"
        )


def fmt(value: Any, digits: int = 4) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "config_id",
        "data_mode",
        "num_workers",
        "batch_size",
        "vae_latent_stat",
        "measured_steps",
        "mean_step_time_s",
        "mean_end_to_end_step_time_s",
        "samples_s_global",
        "samples_s_global_end_to_end",
        "speedup_vs_baseline",
        "speedup_e2e_vs_baseline",
        "mean_input_wait_time_s",
        "peak_memory_gb",
        "mean_loss",
        "latent_cache_dir",
        "source_csvs",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "NA") for field in fields})


def write_markdown(path: Path, rows: list[dict[str, Any]], baseline_config: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Latent Cache Training Summary",
        "",
        f"Baseline config: `{baseline_config}`",
        "",
        "| config_id | mode | latent stat | workers | steps | step_time_s | e2e_step_s | samples/s | e2e samples/s | speedup | e2e speedup | input_wait_s | peak_mem_gb |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["config_id"]),
                    str(row["data_mode"]),
                    str(row["vae_latent_stat"]),
                    str(row["num_workers"]),
                    str(row["measured_steps"]),
                    fmt(row["mean_step_time_s"]),
                    fmt(row["mean_end_to_end_step_time_s"]),
                    fmt(row["samples_s_global"]),
                    fmt(row["samples_s_global_end_to_end"]),
                    fmt(row["speedup_vs_baseline"]),
                    fmt(row["speedup_e2e_vs_baseline"]),
                    fmt(row["mean_input_wait_time_s"]),
                    fmt(row["peak_memory_gb"]),
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    rows = read_rows(args.input)
    if not rows:
        raise SystemExit("No rows found.")
    summary = summarize(rows)
    add_ratios(summary, args.baseline_config)
    write_csv(args.output_csv, summary)
    write_markdown(args.output_md, summary, args.baseline_config)
    print(f"Wrote CSV summary: {args.output_csv}")
    print(f"Wrote Markdown summary: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
