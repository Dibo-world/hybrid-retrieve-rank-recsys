"""Console progress reporting shared by long-running pipeline stages."""

from __future__ import annotations

from contextlib import contextmanager
import sys
import time
from typing import Iterator, TextIO


class ProgressReporter:
    """Print a deterministic overall bar and nested progress updates."""

    def __init__(self, total_steps: int, stream: TextIO | None = None) -> None:
        if total_steps < 1:
            raise ValueError("total_steps must be at least 1")
        self.total_steps = total_steps
        self.completed_steps = 0
        self.stream = stream or sys.stdout
        self.active_step: int | None = None

    @staticmethod
    def _bar(fraction: float, width: int = 20) -> str:
        fraction = min(1.0, max(0.0, fraction))
        filled = int(fraction * width)
        return f"[{'#' * filled}{'.' * (width - filled)}]"

    def _print(self, fraction: float, message: str) -> None:
        fraction = min(1.0, max(0.0, fraction))
        percent = int(fraction * 100)
        print(
            f"{percent:3d}% {self._bar(fraction)} {message}",
            file=self.stream,
            flush=True,
        )

    @contextmanager
    def task(self, label: str) -> Iterator[None]:
        if self.active_step is not None:
            raise RuntimeError("Progress tasks cannot be nested")
        if self.completed_steps >= self.total_steps:
            raise RuntimeError("Progress reporter has no remaining steps")
        self.active_step = self.completed_steps + 1
        started = time.perf_counter()
        self._print(
            self.completed_steps / self.total_steps,
            f"RUNNING step {self.active_step}/{self.total_steps}: {label}",
        )
        try:
            yield
        except Exception:
            elapsed = time.perf_counter() - started
            self._print(
                self.completed_steps / self.total_steps,
                f"FAILED step {self.active_step}/{self.total_steps}: {label} "
                f"({elapsed:.1f}s)",
            )
            self.active_step = None
            raise
        else:
            elapsed = time.perf_counter() - started
            finished_step = self.active_step
            self.completed_steps += 1
            self._print(
                self.completed_steps / self.total_steps,
                f"DONE step {finished_step}/{self.total_steps}: {label} "
                f"({elapsed:.1f}s)",
            )
            self.active_step = None

    def update(self, current: int | float, total: int | float, label: str) -> None:
        if self.active_step is None:
            raise RuntimeError("Progress updates require an active task")
        if total <= 0 or current < 0:
            raise ValueError("Progress update requires total > 0 and current >= 0")
        local_fraction = min(1.0, current / total)
        overall_fraction = (
            self.completed_steps + local_fraction
        ) / self.total_steps
        self._print(
            overall_fraction,
            f"RUNNING step {self.active_step}/{self.total_steps}: "
            f"{label} ({current:g}/{total:g})",
        )

    def detail(self, message: str) -> None:
        print(f"    - {message}", file=self.stream, flush=True)
