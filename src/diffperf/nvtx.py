"""Profiler range helpers with graceful CPU-only fallback."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from typing import Iterator


@contextmanager
def profile_range(name: str) -> Iterator[None]:
    """Annotate a code block for torch profiler and NVTX when available."""
    try:
        import torch
    except Exception:
        yield
        return

    record_function = getattr(getattr(torch, "profiler", None), "record_function", None)
    record_context = record_function(name) if record_function is not None else nullcontext()

    nvtx_pushed = False
    with record_context:
        try:
            if torch.cuda.is_available() and hasattr(torch.cuda, "nvtx"):
                try:
                    torch.cuda.nvtx.range_push(name)
                    nvtx_pushed = True
                except Exception:
                    nvtx_pushed = False
            yield
        finally:
            if nvtx_pushed:
                try:
                    torch.cuda.nvtx.range_pop()
                except Exception:
                    pass
