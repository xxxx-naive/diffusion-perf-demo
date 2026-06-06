#!/usr/bin/env python
"""Summarize manual SD1.5 inference ablation CSV results."""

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

from diffperf.metrics import write_json


NUMERIC_FIELDS = (
    "total_latency_s",
    "text_encode_s",
    "prepare_latents_s",
    "denoising_loop_s",
    "unet_forward_total_s",
    "cfg_combine_total_s",
    "scheduler_step_total_s",
    "vae_decode_s",
    "postprocess_s",
    "peak_memory_gb",
)

CONFIG_FIELDS = (
    "model_id",
    "height",
    "width",
    "steps",
    "guidance_scale",
    "dtype",
    "batch_size",
    "scheduler",
    "attention_slicing",
    "attention_slicing_applied",
    "vae_slicing",
    "vae_slicing_applied",
    "cache_prompt_embeds",
    "channels_last",
    "channels_last_applied",
    "compile_unet",
    "compile_unet_applied",
    "compile_vae",
    "compile_vae_applied",
    "compile_vae_runtime_failed",
    "disable_safety_checker",
    "attention_backend",
    "attention_backend_applied",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate manual SD1.5 inference ablation CSV rows into summary tables."
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("results/infer/raw/manual_sd15_ablation.csv"),
    )
    parser.add_argument(
        "--run-id",
        default="latest",
        help="'latest' picks the newest ablation_run_id in the CSV; 'all' disables run filtering.",
    )
    parser.add_argument(
        "--baseline-case",
        default="baseline",
        help="Case used for speedup and memory delta.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/infer/analysis/manual_sd15_ablation_summary.csv"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("results/infer/analysis/manual_sd15_ablation_summary.json"),
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        help="Optional Markdown report path, for example RESULTS.md.",
    )
    parser.add_argument(
        "--sort-by",
        choices=("case", "latency", "speedup", "memory"),
        default="case",
    )
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"CSV does not exist: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def latest_run_id(rows: list[dict[str, str]]) -> str:
    run_ids = sorted({row.get("ablation_run_id", "") for row in rows if row.get("ablation_run_id")})
    if not run_ids:
        raise ValueError("No ablation_run_id values found. Pass --run-id all to summarize all rows.")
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
        if raw == "":
            continue
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return values


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.fmean(values)


def median(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.median(values)


def stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return statistics.stdev(values)


def first_nonempty(rows: list[dict[str, str]], field: str) -> str:
    for row in rows:
        value = row.get(field, "")
        if value != "":
            return value
    return ""


def group_key(row: dict[str, str]) -> str:
    case = row.get("ablation_case", "")
    if case:
        return case
    parts = []
    for field in (
        "scheduler",
        "cache_prompt_embeds",
        "channels_last",
        "attention_backend",
        "attention_slicing",
        "vae_slicing",
        "compile_unet",
        "compile_vae",
    ):
        parts.append(f"{field}={row.get(field, '')}")
    return ";".join(parts)


def summarize_case(case: str, rows: list[dict[str, str]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "ablation_case": case,
        "n": len(rows),
    }
    for field in CONFIG_FIELDS:
        summary[field] = first_nonempty(rows, field)

    for field in NUMERIC_FIELDS:
        values = float_values(rows, field)
        if not values:
            summary[f"{field}_mean"] = None
            summary[f"{field}_median"] = None
            summary[f"{field}_std"] = None
            summary[f"{field}_min"] = None
            summary[f"{field}_max"] = None
            continue
        summary[f"{field}_mean"] = mean(values)
        summary[f"{field}_median"] = median(values)
        summary[f"{field}_std"] = stdev(values)
        summary[f"{field}_min"] = min(values)
        summary[f"{field}_max"] = max(values)

    total = summary.get("total_latency_s_mean")
    unet = summary.get("unet_forward_total_s_mean")
    summary["unet_share_of_total"] = unet / total if total and unet else None
    return summary


def add_baseline_comparison(summaries: list[dict[str, Any]], baseline_case: str) -> None:
    baseline = next((item for item in summaries if item["ablation_case"] == baseline_case), None)
    if baseline is None:
        print(
            f"WARNING: baseline case {baseline_case!r} not found; speedup columns will be blank.",
            file=sys.stderr,
        )
        for item in summaries:
            item["speedup_vs_baseline"] = None
            item["memory_delta_vs_baseline_gb"] = None
        return

    baseline_latency = baseline.get("total_latency_s_mean")
    baseline_memory = baseline.get("peak_memory_gb_mean")
    for item in summaries:
        latency = item.get("total_latency_s_mean")
        memory = item.get("peak_memory_gb_mean")
        item["speedup_vs_baseline"] = (
            baseline_latency / latency if baseline_latency and latency else None
        )
        item["memory_delta_vs_baseline_gb"] = (
            memory - baseline_memory if baseline_memory is not None and memory is not None else None
        )


def sort_summaries(summaries: list[dict[str, Any]], sort_by: str) -> list[dict[str, Any]]:
    if sort_by == "latency":
        return sorted(summaries, key=lambda item: item.get("total_latency_s_mean") or float("inf"))
    if sort_by == "speedup":
        return sorted(summaries, key=lambda item: item.get("speedup_vs_baseline") or -1.0, reverse=True)
    if sort_by == "memory":
        return sorted(summaries, key=lambda item: item.get("peak_memory_gb_mean") or float("inf"))
    return sorted(summaries, key=lambda item: item["ablation_case"])


def format_float(value: Any, digits: int = 4) -> str:
    if value is None:
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def print_table(summaries: list[dict[str, Any]]) -> None:
    columns = (
        ("case", "ablation_case"),
        ("n", "n"),
        ("lat_mean_s", "total_latency_s_mean"),
        ("speedup", "speedup_vs_baseline"),
        ("mem_gb", "peak_memory_gb_mean"),
        ("mem_delta_gb", "memory_delta_vs_baseline_gb"),
        ("unet_mean_s", "unet_forward_total_s_mean"),
        ("unet_share", "unet_share_of_total"),
        ("post_mean_s", "postprocess_s_mean"),
    )
    widths = {title: len(title) for title, _field in columns}
    rendered_rows: list[dict[str, str]] = []
    for item in summaries:
        rendered: dict[str, str] = {}
        for title, field in columns:
            value = item.get(field)
            if field == "n":
                text = str(value)
            elif field == "ablation_case":
                text = str(value)
            else:
                text = format_float(value)
            rendered[title] = text
            widths[title] = max(widths[title], len(text))
        rendered_rows.append(rendered)

    header = "  ".join(title.ljust(widths[title]) for title, _field in columns)
    print(header)
    print("  ".join("-" * widths[title] for title, _field in columns))
    for rendered in rendered_rows:
        print("  ".join(rendered[title].ljust(widths[title]) for title, _field in columns))


def write_summary_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for item in summaries:
        for key in item:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)


def write_markdown(path: Path, summaries: list[dict[str, Any]], run_id: str, source_csv: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Results",
        "",
        "## Manual SD1.5 Inference Ablation",
        "",
        "This table was generated by `scripts/analyze_infer_ablation.py` from raw benchmark CSV rows.",
        "",
        f"- Run id: `{run_id}`",
        f"- Source CSV: `{source_csv}`",
        "- Workload: SD1.5 manual benchmark, 512x512, batch size 1, fp16, 150 denoising steps, 2 warmup runs, 12 measured runs per case.",
        "",
        "| Case | n | Latency Mean (s) | Speedup vs Baseline | Peak Memory (GiB) | Memory Delta (GiB) | UNet Mean (s) | UNet Share |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summaries:
        lines.append(
            "| "
            f"{item['ablation_case']} | "
            f"{item['n']} | "
            f"{format_float(item.get('total_latency_s_mean'))} | "
            f"{format_float(item.get('speedup_vs_baseline'))} | "
            f"{format_float(item.get('peak_memory_gb_mean'))} | "
            f"{format_float(item.get('memory_delta_vs_baseline_gb'))} | "
            f"{format_float(item.get('unet_forward_total_s_mean'))} | "
            f"{format_float(item.get('unet_share_of_total'))} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- These are steady-state measured rows; warmup rows are not included.",
            "- Each ablation case changes one factor from the baseline.",
            "- `torch.compile` is intentionally excluded from this core table and should be run as a separate compile suite because first compile has cold-start cost.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    rows = read_rows(args.csv_path)
    run_id, rows = filter_rows(rows, args.run_id)

    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(group_key(row), []).append(row)

    summaries = [summarize_case(case, case_rows) for case, case_rows in groups.items()]
    add_baseline_comparison(summaries, args.baseline_case)
    summaries = sort_summaries(summaries, args.sort_by)

    for item in summaries:
        item["ablation_run_id"] = run_id
        item["source_csv"] = str(args.csv_path)

    print(f"Ablation run id: {run_id}")
    print(f"Source rows: {len(rows)}")
    print_table(summaries)

    write_summary_csv(args.output_csv, summaries)
    write_json(args.output_json, summaries)
    if args.output_markdown:
        write_markdown(args.output_markdown, summaries, run_id, args.csv_path)
    print()
    print(f"Wrote summary CSV: {args.output_csv}")
    print(f"Wrote summary JSON: {args.output_json}")
    if args.output_markdown:
        print(f"Wrote Markdown report: {args.output_markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
