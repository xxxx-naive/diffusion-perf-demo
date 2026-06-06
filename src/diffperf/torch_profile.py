"""Small helpers for PyTorch profiler trace export."""

from __future__ import annotations

import csv
from contextlib import contextmanager, nullcontext
from pathlib import Path
import sys
from typing import Any, Iterator, Mapping

from diffperf.metrics import write_json


def warn(message: str) -> None:
    print(f"WARNING: {message}", file=sys.stderr)


@contextmanager
def torch_profiler_context(
    *,
    torch: Any,
    enabled: bool,
    record_shapes: bool,
    profile_memory: bool,
    with_stack: bool,
) -> Iterator[Any | None]:
    """Create a torch.profiler context when requested.

    The profiler is intentionally opt-in because it adds overhead and should be
    used for explanation, not for final latency numbers.
    """
    if not enabled:
        with nullcontext(None) as profiler:
            yield profiler
        return

    profiler_module = getattr(torch, "profiler", None)
    if profiler_module is None:
        warn("--torch-profiler requested but torch.profiler is unavailable; skipping.")
        with nullcontext(None) as profiler:
            yield profiler
        return

    profile_fn = getattr(profiler_module, "profile", None)
    profiler_activity = getattr(profiler_module, "ProfilerActivity", None)
    if profile_fn is None or profiler_activity is None:
        warn("--torch-profiler requested but profiler APIs are unavailable; skipping.")
        with nullcontext(None) as profiler:
            yield profiler
        return

    activities = [profiler_activity.CPU]
    if torch.cuda.is_available():
        activities.append(profiler_activity.CUDA)
    else:
        warn("CUDA is unavailable; torch.profiler will record CPU activity only.")

    profile_kwargs = {
        "activities": activities,
        "record_shapes": record_shapes,
        "profile_memory": profile_memory,
        "with_stack": with_stack,
        "acc_events": True,
    }
    try:
        context = profile_fn(**profile_kwargs)
    except TypeError:
        profile_kwargs.pop("acc_events", None)
        context = profile_fn(**profile_kwargs)

    with context as profiler:
        yield profiler


def _metric(event: Any, names: tuple[str, ...]) -> float:
    for name in names:
        value = getattr(event, name, None)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                return 0.0
    return 0.0


def _memory_mb(event: Any, names: tuple[str, ...]) -> float:
    return _metric(event, names) / 1024**2


def _time_ms(event: Any, names: tuple[str, ...]) -> float:
    # PyTorch profiler FunctionEventAvg time fields are reported in microseconds.
    return _metric(event, names) / 1000.0


def _sort_metric(event: Any, sort_by: str) -> float:
    aliases = {
        "self_cuda_time_total": ("self_cuda_time_total", "self_device_time_total"),
        "cuda_time_total": ("cuda_time_total", "device_time_total"),
        "self_device_time_total": ("self_device_time_total", "self_cuda_time_total"),
        "device_time_total": ("device_time_total", "cuda_time_total"),
    }
    return _metric(event, aliases.get(sort_by, (sort_by,)))


def _input_shapes(event: Any) -> str:
    shapes = getattr(event, "input_shapes", None)
    if not shapes:
        return ""
    return str(shapes)


def profiler_top_ops(
    *,
    profiler: Any,
    sort_by: str,
    row_limit: int,
    group_by_input_shape: bool,
    extra_fields: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Return top profiler rows as plain dictionaries."""
    try:
        averages = profiler.key_averages(group_by_input_shape=group_by_input_shape)
    except TypeError:
        averages = profiler.key_averages()

    events = list(averages)
    events = sorted(events, key=lambda event: _sort_metric(event, sort_by), reverse=True)
    rows: list[dict[str, Any]] = []
    for rank, event in enumerate(events[:row_limit], start=1):
        row = {
            **extra_fields,
            "rank": rank,
            "op_name": getattr(event, "key", ""),
            "calls": getattr(event, "count", ""),
            "self_cpu_time_total_ms": _time_ms(event, ("self_cpu_time_total",)),
            "cpu_time_total_ms": _time_ms(event, ("cpu_time_total",)),
            "self_cuda_time_total_ms": _time_ms(
                event,
                ("self_cuda_time_total", "self_device_time_total"),
            ),
            "cuda_time_total_ms": _time_ms(
                event,
                ("cuda_time_total", "device_time_total"),
            ),
            "cpu_memory_usage_mb": _memory_mb(event, ("cpu_memory_usage",)),
            "cuda_memory_usage_mb": _memory_mb(
                event,
                ("cuda_memory_usage", "device_memory_usage"),
            ),
            "input_shapes": _input_shapes(event),
        }
        rows.append(row)
    return rows


def write_profiler_rows(path: Path, rows: list[dict[str, Any]]) -> None:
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


def profiler_table(
    *,
    profiler: Any,
    sort_by: str,
    row_limit: int,
    group_by_input_shape: bool,
) -> str:
    try:
        averages = profiler.key_averages(group_by_input_shape=group_by_input_shape)
    except TypeError:
        averages = profiler.key_averages()
    try:
        return averages.table(sort_by=sort_by, row_limit=row_limit)
    except Exception as exc:
        fallback = "self_cpu_time_total"
        warn(
            f"Could not sort torch.profiler table by {sort_by!r}; "
            f"falling back to {fallback!r}. {type(exc).__name__}: {exc}"
        )
        return averages.table(sort_by=fallback, row_limit=row_limit)


def export_profiler_outputs(
    *,
    profiler: Any,
    output_dir: Path,
    profile_name: str,
    sort_by: str,
    row_limit: int,
    group_by_input_shape: bool,
    extra_fields: Mapping[str, Any],
) -> dict[str, str]:
    """Export Chrome trace JSON, text table, top-op CSV, and metadata JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / f"{profile_name}.json"
    table_path = output_dir / f"{profile_name}_table.txt"
    top_ops_path = output_dir / f"{profile_name}_top_ops.csv"
    metadata_path = output_dir / f"{profile_name}_metadata.json"

    profiler.export_chrome_trace(str(trace_path))
    table_text = profiler_table(
        profiler=profiler,
        sort_by=sort_by,
        row_limit=row_limit,
        group_by_input_shape=group_by_input_shape,
    )
    table_path.write_text(table_text + "\n", encoding="utf-8")
    rows = profiler_top_ops(
        profiler=profiler,
        sort_by=sort_by,
        row_limit=row_limit,
        group_by_input_shape=group_by_input_shape,
        extra_fields=extra_fields,
    )
    write_profiler_rows(top_ops_path, rows)
    write_json(
        metadata_path,
        {
            **dict(extra_fields),
            "trace_path": str(trace_path),
            "table_path": str(table_path),
            "top_ops_path": str(top_ops_path),
            "sort_by": sort_by,
            "row_limit": row_limit,
            "group_by_input_shape": group_by_input_shape,
        },
    )
    return {
        "trace_path": str(trace_path),
        "table_path": str(table_path),
        "top_ops_path": str(top_ops_path),
        "metadata_path": str(metadata_path),
    }
