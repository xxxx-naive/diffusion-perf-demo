#!/usr/bin/env python
"""Inspect the local Crello parquet dataset before exporting LoRA subsets."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from diffperf.metrics import write_json


DEFAULT_CRELL0_ROOT = Path("/data2/xyf25/datasets/crello_full")


def require_pyarrow() -> Any:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit(
            "pyarrow is required to read Crello parquet files. "
            "Install Part B dependencies with: "
            "python -m pip install -r requirements-train.txt"
        ) from exc
    return pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect local Crello parquet files and write a JSON schema/size report."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_CRELL0_ROOT)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("results/train/data/crello_probe.json"),
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=3,
        help="Number of rows to inspect from the first train parquet file.",
    )
    return parser.parse_args()


def split_name(path: Path) -> str:
    return path.name.split("-", 1)[0]


def summarize_value(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray)):
        return {"type": "bytes", "bytes": len(value)}
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            result[key] = summarize_value(item)
        return result
    if isinstance(value, list):
        preview = [summarize_value(item) for item in value[:3]]
        return {"type": "list", "len": len(value), "preview": preview}
    text = str(value)
    if len(text) > 200:
        text = text[:200] + "..."
    return {"type": type(value).__name__, "value": text}


def main() -> int:
    args = parse_args()
    pq = require_pyarrow()
    data_dir = args.dataset_root / "data"
    files = [Path(path) for path in sorted(glob.glob(str(data_dir / "*.parquet")))]
    if not files:
        raise SystemExit(f"No parquet files found under {data_dir}")

    by_split: dict[str, dict[str, Any]] = {}
    for path in files:
        split = split_name(path)
        parquet_file = pq.ParquetFile(path)
        record = by_split.setdefault(
            split,
            {"files": 0, "rows": 0, "bytes": 0, "file_names": []},
        )
        record["files"] += 1
        record["rows"] += parquet_file.metadata.num_rows
        record["bytes"] += path.stat().st_size
        record["file_names"].append(path.name)

    first_train = next((path for path in files if split_name(path) == "train"), files[0])
    parquet_file = pq.ParquetFile(first_train)
    schema = str(parquet_file.schema_arrow)
    sample_table = parquet_file.read_row_group(0).slice(0, args.sample_rows)
    sample_rows = []
    for row in sample_table.to_pylist():
        sample_rows.append({key: summarize_value(value) for key, value in row.items()})

    report = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "dataset_root": str(args.dataset_root),
        "data_dir": str(data_dir),
        "total_files": len(files),
        "total_bytes": sum(path.stat().st_size for path in files),
        "splits": by_split,
        "schema_source_file": str(first_train),
        "schema": schema,
        "sample_rows": sample_rows,
    }
    write_json(args.output_json, report)

    print(json.dumps({k: v for k, v in report.items() if k != "sample_rows"}, indent=2))
    print(f"Wrote probe report: {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
