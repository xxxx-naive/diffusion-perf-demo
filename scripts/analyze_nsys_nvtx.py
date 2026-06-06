#!/usr/bin/env python
"""Extract NVTX range summaries from Nsight Systems stats text files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from diffperf.metrics import write_json


NVTX_ROW_RE = re.compile(
    r"^\s*"
    r"(?P<time_pct>\d+(?:\.\d+)?)\s+"
    r"(?P<total_time_ns>\d+)\s+"
    r"(?P<instances>\d+)\s+"
    r"(?P<avg_ns>\d+(?:\.\d+)?)\s+"
    r"(?P<med_ns>\d+(?:\.\d+)?)\s+"
    r"(?P<min_ns>\d+)\s+"
    r"(?P<max_ns>\d+)\s+"
    r"(?P<stddev_ns>\d+(?:\.\d+)?)\s+"
    r"(?P<style>\S+)\s+"
    r"(?P<range>.+?)\s*$"
)

KEY_RANGES = (
    "denoising_loop",
    "unet_forward",
    "text_encode",
    "vae_decode",
    "postprocess",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse NVTX Range Summary rows from nsys stats text output."
    )
    parser.add_argument(
        "--stats-dir",
        type=Path,
        default=Path("traces/infer/nsys/ablation"),
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/infer/analysis/nsys_nvtx_summary.csv"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("results/infer/analysis/nsys_nvtx_summary.json"),
    )
    parser.add_argument(
        "--ranges",
        nargs="+",
        default=list(KEY_RANGES),
        help="Range names to print in the terminal table. All parsed rows are written to files.",
    )
    return parser.parse_args()


def case_from_path(path: Path, run_id: str) -> str:
    prefix = f"{run_id}_"
    suffix = "_stats.txt"
    name = path.name
    if name.startswith(prefix) and name.endswith(suffix):
        return name[len(prefix) : -len(suffix)]
    return path.stem


def parse_stats_file(path: Path, run_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    case = case_from_path(path, run_id)
    in_nvtx = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(" ** NVTX Range Summary"):
            in_nvtx = True
            continue
        if in_nvtx and line.startswith(" ** "):
            break
        if not in_nvtx:
            continue

        match = NVTX_ROW_RE.match(line)
        if not match:
            continue

        item = match.groupdict()
        range_name = item["range"].strip()
        if range_name.startswith(":"):
            range_name = range_name[1:]
        row: dict[str, Any] = {
            "run_id": run_id,
            "case": case,
            "range": range_name,
            "time_pct": float(item["time_pct"]),
            "total_time_ns": int(item["total_time_ns"]),
            "total_time_s": int(item["total_time_ns"]) / 1e9,
            "instances": int(item["instances"]),
            "avg_ms": float(item["avg_ns"]) / 1e6,
            "med_ms": float(item["med_ns"]) / 1e6,
            "min_ms": int(item["min_ns"]) / 1e6,
            "max_ms": int(item["max_ns"]) / 1e6,
            "stddev_ms": float(item["stddev_ns"]) / 1e6,
            "style": item["style"],
            "source": str(path),
        }
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_float(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def print_key_table(rows: list[dict[str, Any]], ranges: list[str]) -> None:
    filtered = [row for row in rows if row["range"] in set(ranges)]
    columns = (
        ("case", "case"),
        ("range", "range"),
        ("total_s", "total_time_s"),
        ("instances", "instances"),
        ("avg_ms", "avg_ms"),
        ("time_pct", "time_pct"),
    )
    widths = {title: len(title) for title, _field in columns}
    rendered_rows: list[dict[str, str]] = []
    for row in sorted(filtered, key=lambda item: (item["case"], ranges.index(item["range"]) if item["range"] in ranges else 999)):
        rendered: dict[str, str] = {}
        for title, field in columns:
            value = row[field]
            text = str(value) if field in ("case", "range", "instances") else format_float(value)
            rendered[title] = text
            widths[title] = max(widths[title], len(text))
        rendered_rows.append(rendered)

    header = "  ".join(title.ljust(widths[title]) for title, _field in columns)
    print(header)
    print("  ".join("-" * widths[title] for title, _field in columns))
    for row in rendered_rows:
        print("  ".join(row[title].ljust(widths[title]) for title, _field in columns))


def main() -> int:
    args = parse_args()
    paths = sorted(args.stats_dir.glob(f"{args.run_id}_*_stats.txt"))
    if not paths:
        raise FileNotFoundError(
            f"No stats files found under {args.stats_dir} for run id {args.run_id!r}"
        )

    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(parse_stats_file(path, args.run_id))

    print(f"Parsed stats files: {len(paths)}")
    print(f"Parsed NVTX rows: {len(rows)}")
    print_key_table(rows, args.ranges)

    write_csv(args.output_csv, rows)
    write_json(args.output_json, rows)
    print()
    print(f"Wrote NVTX CSV: {args.output_csv}")
    print(f"Wrote NVTX JSON: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
