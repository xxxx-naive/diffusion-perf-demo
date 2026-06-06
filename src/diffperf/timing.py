"""Timing helpers for CPU wall time and CUDA event time."""

from __future__ import annotations

from time import perf_counter
from typing import Any


class WallTimer:
    """Context manager for wall-clock timing in milliseconds."""

    def __init__(self) -> None:
        self.start_time: float | None = None
        self.end_time: float | None = None
        self.elapsed_ms: float | None = None

    def __enter__(self) -> "WallTimer":
        self.start_time = perf_counter()
        self.end_time = None
        self.elapsed_ms = None
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def stop(self) -> float:
        if self.start_time is None:
            raise RuntimeError("WallTimer.stop() called before start.")
        self.end_time = perf_counter()
        self.elapsed_ms = (self.end_time - self.start_time) * 1000.0
        return self.elapsed_ms


class CudaTimer:
    """Context manager for CUDA event timing in milliseconds.

    The timer synchronizes before recording the start event and after recording
    the end event. This prevents asynchronous CUDA work from leaking into or out
    of the measured range.
    """

    def __init__(self, device: int | str | None = None) -> None:
        self.device = device
        self.start_event: Any = None
        self.end_event: Any = None
        self.elapsed_ms: float | None = None
        self._torch: Any = None

    def __enter__(self) -> "CudaTimer":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CudaTimer requires CUDA, but torch.cuda is not available.")

        self._torch = torch
        if self.device is None:
            self.device = torch.cuda.current_device()

        torch.cuda.synchronize(self.device)
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)
        self.start_event.record(torch.cuda.current_stream(self.device))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def stop(self) -> float:
        if self._torch is None or self.start_event is None or self.end_event is None:
            raise RuntimeError("CudaTimer.stop() called before start.")

        self.end_event.record(self._torch.cuda.current_stream(self.device))
        self._torch.cuda.synchronize(self.device)
        self.elapsed_ms = float(self.start_event.elapsed_time(self.end_event))
        return self.elapsed_ms
