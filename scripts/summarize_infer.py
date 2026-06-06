#!/usr/bin/env python
"""Summarize inference benchmark CSV files by config_id."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


SCHEDULER_ORDER = {
    "default": 0,
    "ddim": 1,
    "euler": 2,
    "dpmpp": 3,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate one or more inference CSV files into Markdown and CSV tables."
    )
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=Path("results/infer/raw/scheduler_ablation.csv"),
        help="One or more raw CSV files produced by inference benchmark scripts.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/infer/tables/scheduler_summary.md"),
        help="Markdown summary table path.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/infer/tables/scheduler_summary.csv"),
        help="CSV summary table path.",
    )
    parser.add_argument(
        "--baseline-config",
        default="default_steps_50",
        help="Config id used as speedup baseline.",
    )
    parser.add_argument(
        "--run-id",
        default="latest",
        help="'latest' uses the newest ablation_run_id in the CSV; 'all' aggregates all rows.",
    )
    parser.add_argument(
        "--results-md",
        type=Path,
        default=Path("RESULTS.md"),
        help="RESULTS.md path to update with a reference to the summary table.",
    )
    parser.add_argument(
        "--no-update-results",
        action="store_true",
        help="Do not update RESULTS.md.",
    )
    return parser.parse_args()


def input_paths(value: Path | list[Path]) -> list[Path]:
    return value if isinstance(value, list) else [value]


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Input CSV does not exist: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["_source_csv"] = str(path)
    return rows


def read_all_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        rows.extend(read_rows(path))
    return rows


def latest_run_id(rows: list[dict[str, str]]) -> str:
    run_ids = sorted({row.get("ablation_run_id", "") for row in rows if row.get("ablation_run_id")})
    if not run_ids:
        raise ValueError("No ablation_run_id values found. Pass --run-id all to aggregate all rows.")
    return run_ids[-1]


def filter_rows(rows: list[dict[str, str]], run_id: str) -> tuple[str, list[dict[str, str]]]:
    if run_id == "all":
        return run_id, rows
    if run_id == "latest":
        run_id = latest_run_id(rows)
    filtered = [row for row in rows if row.get("ablation_run_id", "") == run_id]
    if not filtered:
        raise ValueError(f"No rows found for ablation_run_id={run_id!r}")
    return run_id, filtered


def float_values(rows: list[dict[str, str]], field: str) -> list[float]:
    values = []
    for row in rows:
        raw = row.get(field, "")
        if not raw:
            continue
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return values


def first_float_values(rows: list[dict[str, str]], fields: tuple[str, ...]) -> list[float]:
    for field in fields:
        values = float_values(rows, field)
        if values:
            return values
    return []


def first_nonempty(rows: list[dict[str, str]], field: str) -> str:
    for row in rows:
        value = row.get(field, "")
        if value:
            return value
    return ""


def parse_image_path(raw: str) -> str:
    if not raw:
        return ""
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if isinstance(value, list) and value:
        return str(value[0])
    if isinstance(value, str):
        return value
    return ""


def config_id_for_row(row: dict[str, str]) -> str:
    config_id = row.get("config_id", "")
    if config_id:
        return config_id
    scheduler = row.get("scheduler", "")
    steps = row.get("steps", "")
    if scheduler and steps:
        return f"{scheduler}_steps_{steps}"
    return row.get("ablation_case", "") or "unknown"


def summarize_config(config_id: str, rows: list[dict[str, str]]) -> dict[str, Any]:
    latencies = first_float_values(rows, ("total_latency_s", "wall_time_s"))
    cuda_events = first_float_values(rows, ("cuda_event_time_s", "cuda_event_s"))
    memory = first_float_values(rows, ("peak_memory_gb", "peak_mem_gb"))
    scheduler = first_nonempty(rows, "scheduler")
    steps = first_nonempty(rows, "steps")
    image = parse_image_path(first_nonempty(rows, "image_path"))
    mean_latency = statistics.fmean(latencies) if latencies else None
    std_latency = statistics.stdev(latencies) if len(latencies) > 1 else 0.0
    median_latency = statistics.median(latencies) if latencies else None
    mean_cuda_event = statistics.fmean(cuda_events) if cuda_events else None
    mean_memory = statistics.fmean(memory) if memory else None
    source_csvs = sorted({row.get("_source_csv", "") for row in rows if row.get("_source_csv")})
    return {
        "config_id": config_id,
        "scheduler": scheduler,
        "steps": int(float(steps)) if steps else None,
        "count": len(latencies),
        "mean_latency_s": mean_latency,
        "std_latency_s": std_latency,
        "median_latency_s": median_latency,
        "mean_cuda_event_s": mean_cuda_event,
        "mean_peak_memory_gb": mean_memory,
        "source_csvs": ";".join(source_csvs),
        "image": image,
    }


def add_speedups(summaries: list[dict[str, Any]], baseline_config: str) -> None:
    baseline = next((item for item in summaries if item["config_id"] == baseline_config), None)
    if baseline is None or not baseline.get("mean_latency_s"):
        raise ValueError(f"Baseline config not found or invalid: {baseline_config}")
    baseline_latency = baseline["mean_latency_s"]
    for item in summaries:
        latency = item.get("mean_latency_s")
        item["speedup"] = baseline_latency / latency if latency else None


def sort_key(item: dict[str, Any]) -> tuple[int, int, str]:
    scheduler = str(item.get("scheduler", ""))
    steps = item.get("steps")
    return (
        SCHEDULER_ORDER.get(scheduler, 999),
        -(int(steps) if steps is not None else -1),
        item["config_id"],
    )


def format_float(value: Any, digits: int = 4) -> str:
    if value is None:
        return ""
    return f"{float(value):.{digits}f}"


def format_speedup(value: Any) -> str:
    if value is None:
        return ""
    return f"{float(value):.2f}x"


def markdown_link(path: str) -> str:
    if not path:
        return ""
    return f"[image]({path})"


def write_csv_summary(path: Path, summaries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "config_id",
        "scheduler",
        "steps",
        "count",
        "mean_latency_s",
        "std_latency_s",
        "median_latency_s",
        "mean_cuda_event_s",
        "mean_peak_memory_gb",
        "speedup",
        "image",
        "source_csvs",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in summaries:
            writer.writerow({field: item.get(field) for field in fieldnames})


def write_markdown(
    *,
    path: Path,
    summaries: list[dict[str, Any]],
    run_id: str,
    source_csv: Path,
    baseline_config: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Scheduler / Step Reduction Summary",
        "",
        "This table was generated by `scripts/summarize_infer.py` from raw CSV rows.",
        "",
        f"- Run id: `{run_id}`",
        f"- Source CSV: `{source_csv}`",
        f"- Baseline config: `{baseline_config}`",
        "- Workload: SD1.5 manual benchmark, 512x512, batch size 1, fp16.",
        "- Note: lower step counts are a quality-latency trade-off; image quality is not scored here.",
        "- `mean_cuda_event_s` is blank when the source CSV does not contain CUDA event timing.",
        "",
        "| config_id | scheduler | steps | count | mean_latency_s | std_latency_s | median_latency_s | mean_cuda_event_s | speedup | mean_peak_memory_gb | image |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for item in summaries:
        lines.append(
            "| "
            f"{item['config_id']} | "
            f"{item['scheduler']} | "
            f"{item['steps']} | "
            f"{item['count']} | "
            f"{format_float(item.get('mean_latency_s'))} | "
            f"{format_float(item.get('std_latency_s'))} | "
            f"{format_float(item.get('median_latency_s'))} | "
            f"{format_float(item.get('mean_cuda_event_s'))} | "
            f"{format_speedup(item.get('speedup'))} | "
            f"{format_float(item.get('mean_peak_memory_gb'))} | "
            f"{markdown_link(item.get('image', ''))} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def update_results_md(results_path: Path, summary_path: Path, run_id: str) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    existing = results_path.read_text(encoding="utf-8") if results_path.exists() else "# Results\n"
    marker = "## Scheduler / Step Reduction Ablation"
    section = (
        f"{marker}\n\n"
        "The scheduler / step-reduction table is generated by `scripts/summarize_infer.py`.\n\n"
        f"- Run id: `{run_id}`\n"
        f"- Summary table: [{summary_path}]({summary_path})\n"
        "\n"
    )
    if marker in existing:
        before = existing.split(marker, 1)[0].rstrip()
        after_part = existing.split(marker, 1)[1]
        next_marker_index = after_part.find("\n## ")
        after = after_part[next_marker_index:] if next_marker_index != -1 else ""
        updated = before + "\n\n" + section + after.lstrip("\n")
    else:
        updated = existing.rstrip() + "\n\n" + section
    results_path.write_text(updated, encoding="utf-8")


def print_table(summaries: list[dict[str, Any]]) -> None:
    print("config_id              scheduler  steps  count  mean_latency_s  std_latency_s  median_latency_s  mean_cuda_event_s  speedup  mean_peak_memory_gb")
    print("---------------------  ---------  -----  -----  --------------  -------------  ----------------  -----------------  -------  -------------------")
    for item in summaries:
        print(
            f"{item['config_id']:<21}  "
            f"{item['scheduler']:<9}  "
            f"{item['steps']:>5}  "
            f"{item['count']:>5}  "
            f"{format_float(item.get('mean_latency_s')):>14}  "
            f"{format_float(item.get('std_latency_s')):>13}  "
            f"{format_float(item.get('median_latency_s')):>16}  "
            f"{format_float(item.get('mean_cuda_event_s')):>17}  "
            f"{format_speedup(item.get('speedup')):>7}  "
            f"{format_float(item.get('mean_peak_memory_gb')):>19}"
        )


def main() -> int:
    args = parse_args()
    paths = input_paths(args.input)
    rows = read_all_rows(paths)
    run_id, rows = filter_rows(rows, args.run_id)

    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(config_id_for_row(row), []).append(row)

    summaries = [summarize_config(config_id, config_rows) for config_id, config_rows in groups.items()]
    add_speedups(summaries, args.baseline_config)
    summaries = sorted(summaries, key=sort_key)

    print(f"Run id: {run_id}")
    print(f"Rows: {len(rows)}")
    print_table(summaries)
    source_csv = ", ".join(str(path) for path in paths)
    write_markdown(
        path=args.output,
        summaries=summaries,
        run_id=run_id,
        source_csv=Path(source_csv),
        baseline_config=args.baseline_config,
    )
    write_csv_summary(args.output_csv, summaries)
    print(f"Wrote Markdown summary: {args.output}")
    print(f"Wrote CSV summary: {args.output_csv}")

    if not args.no_update_results:
        update_results_md(args.results_md, args.output, run_id)
        print(f"Updated results reference: {args.results_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
