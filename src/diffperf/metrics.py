"""Small helpers for writing benchmark metrics."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping


def append_csv_row(path: str | Path, row: Mapping[str, Any]) -> Path:
    """Append one row to a CSV file, creating parent directories as needed."""
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    file_has_header = csv_path.exists() and csv_path.stat().st_size > 0
    if file_has_header:
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            existing_rows = list(reader)
        extra_keys = [key for key in row.keys() if key not in fieldnames]
        if extra_keys:
            fieldnames = fieldnames + extra_keys
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(existing_rows)
    else:
        fieldnames = list(row.keys())

    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_has_header:
            writer.writeheader()
        writer.writerow(row)

    return csv_path


def write_json(path: str | Path, obj: Any) -> Path:
    """Write a JSON file, creating parent directories as needed."""
    json_path = Path(path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
    return json_path
