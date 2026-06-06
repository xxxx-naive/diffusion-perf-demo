#!/usr/bin/env python
"""Summarize LoRA training input-wait timing probe CSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize training input timing fields from metrics CSV files.")
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output-md", type=Path, default=Path("results/train/tables/input_timing_summary.md"))
    parser.add_argument("--output-csv", type=Path, default=Path("results/train/tables/input_timing_summary.csv"))
    return parser.parse_args()


def to_float(value: str | None) -> float | None:
    if value is None or value == "" or value == "NA":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def mean(rows: list[dict[str, str]], field: str) -> float | str:
    values = [value for row in rows if (value := to_float(row.get(field))) is not None]
    return statistics.fmean(values) if values else "NA"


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
    summaries: list[dict[str, Any]] = []
    for config_id, group in grouped.items():
        summaries.append(
            {
                "config_id": config_id,
                "num_workers": first(group, "num_workers"),
                "batch_size": first(group, "batch_size"),
                "measured_steps": len(group),
                "mean_step_time_s": mean(group, "step_time_s"),
                "mean_input_wait_time_s": mean(group, "input_wait_time_s"),
                "mean_end_to_end_step_time_s": mean(group, "end_to_end_step_time_s"),
                "mean_compute_excluding_input_s": mean(group, "compute_excluding_input_s"),
                "mean_input_wait_fraction": mean(group, "input_wait_fraction"),
                "samples_s_global": mean(group, "samples_s_global"),
                "samples_s_global_end_to_end": mean(group, "samples_s_global_end_to_end"),
                "source_csvs": ";".join(sorted({row["_source_csv"] for row in group})),
            }
        )
    return sorted(summaries, key=lambda row: str(row["config_id"]))


def fmt(value: Any, digits: int = 6) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "config_id",
        "num_workers",
        "batch_size",
        "measured_steps",
        "mean_step_time_s",
        "mean_input_wait_time_s",
        "mean_end_to_end_step_time_s",
        "mean_compute_excluding_input_s",
        "mean_input_wait_fraction",
        "samples_s_global",
        "samples_s_global_end_to_end",
        "source_csvs",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "NA") for field in fields})


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Training Input Timing Summary",
        "",
        "| config_id | workers | steps | step_time_s | input_wait_s | end_to_end_s | compute_ex_input_s | input_wait_% | samples/s legacy | samples/s e2e |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        wait_fraction = row["mean_input_wait_fraction"]
        wait_pct = wait_fraction * 100.0 if isinstance(wait_fraction, float) else wait_fraction
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["config_id"]),
                    str(row["num_workers"]),
                    str(row["measured_steps"]),
                    fmt(row["mean_step_time_s"]),
                    fmt(row["mean_input_wait_time_s"]),
                    fmt(row["mean_end_to_end_step_time_s"]),
                    fmt(row["mean_compute_excluding_input_s"]),
                    fmt(wait_pct),
                    fmt(row["samples_s_global"]),
                    fmt(row["samples_s_global_end_to_end"]),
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
    summaries = summarize(rows)
    write_csv(args.output_csv, summaries)
    write_markdown(args.output_md, summaries)
    print(f"Wrote CSV summary: {args.output_csv}")
    print(f"Wrote Markdown summary: {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
