"""Stage timing for the pipeline and the experiments.

Timings are wall-clock and hardware dependent; nothing here claims otherwise.
Every recorded run therefore stores the machine and library versions alongside
the numbers (see :func:`environment_summary`), so a table is interpretable later.
"""

from __future__ import annotations

import platform
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

__all__ = ["StageTimer", "environment_summary"]


@dataclass
class StageTimer:
    """Accumulates wall-clock seconds per named pipeline stage.

    Example
    -------
    ::

        timer = StageTimer()
        with timer("segmentation"):
            ...
        timer.to_dict()   # {"segmentation": 1.23, ...}

    Attributes
    ----------
    seconds : dict[str, float]
        Stage name -> accumulated seconds.
    counts : dict[str, int]
        Stage name -> number of measured intervals.
    """

    seconds: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    @contextmanager
    def __call__(self, stage: str) -> Iterator[None]:
        """Time a block and add it to ``stage``."""
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            self.seconds[stage] = self.seconds.get(stage, 0.0) + elapsed
            self.counts[stage] = self.counts.get(stage, 0) + 1

    def add(self, stage: str, seconds: float) -> None:
        """Add a measurement taken elsewhere."""
        self.seconds[stage] = self.seconds.get(stage, 0.0) + float(seconds)
        self.counts[stage] = self.counts.get(stage, 0) + 1

    @property
    def total(self) -> float:
        """Sum over stages (stages may overlap if nested -- they are not here)."""
        return float(sum(self.seconds.values()))

    def to_dict(self) -> dict[str, object]:
        """JSON-friendly timing record."""
        return {
            "seconds": dict(self.seconds),
            "counts": dict(self.counts),
            "total_seconds": self.total,
        }

    def describe(self) -> str:
        """A small table, longest stage first."""
        if not self.seconds:
            return "no timings recorded"
        lines = [f"{'stage':>22} {'seconds':>10} {'calls':>7}"]
        for stage, value in sorted(self.seconds.items(), key=lambda item: -item[1]):
            lines.append(f"{stage:>22} {value:10.3f} {self.counts[stage]:7d}")
        lines.append(f"{'total':>22} {self.total:10.3f}")
        return "\n".join(lines)


def environment_summary() -> dict[str, str]:
    """Platform and library versions, for the run metadata.

    Never raises: a missing optional package is reported as ``"not installed"``
    rather than breaking a long experiment at the very end.
    """
    summary: dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
    }
    for name in ("numpy", "scipy", "sklearn", "PIL", "matplotlib", "yaml"):
        try:
            module = __import__(name)
            summary[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:  # pragma: no cover - environment dependent
            summary[name] = "not installed"
    return summary
