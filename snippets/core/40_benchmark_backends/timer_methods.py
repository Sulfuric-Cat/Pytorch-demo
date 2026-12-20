"""Timer: timeit, blocked_autorange, adaptive_autorange

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs torch.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.benchmark import Timer


def _us(seconds: float) -> float:
    return round(seconds * 1e6, 3)


def _measurement_row(name: str, m: Any) -> dict[str, Any]:
    """The fields of a Measurement worth reading, in microseconds."""
    times = sorted(m.times)
    return {
        "name": name,
        # Each stored time is the average over `number_per_run` executions.
        "runs per measurement": m.number_per_run,
        "measurements": len(times),
        "median us": _us(m.median),
        "mean us": _us(m.mean),
        # Interquartile range: the spread of the middle half of the measurements.
        "iqr us": _us(m.iqr),
        "q25 us": _us(times[len(times) // 4]),
        "q75 us": _us(times[min(len(times) - 1, (3 * len(times)) // 4)]),
        "significant figures": m.significant_figures,
        "warnings": m.has_warnings,
    }


def timer_methods(size: int = 128, number: int = 200) -> dict[str, Any]:
    """The three ways to run a Timer and the Measurement each returns."""
    timer = Timer(
        stmt="torch.linalg.matrix_norm(x @ y)",
        # setup runs once per measurement and is not timed: build inputs here,
        # so that allocation and random number generation stay out of the result.
        setup="y = x.T.contiguous()",
        # Names the statement can see. Passing only what is needed keeps the
        # benchmark independent of whatever else lives in the calling module.
        globals={"torch": torch, "x": torch.randn(size, size)},
        label="matrix_norm(x @ y)",
        sub_label=f"{size} x {size}",
        num_threads=1,
    )
    # timeit(number): like the standard library's timeit, one measurement that
    # averages exactly `number` runs. Simple, but it gives no idea of the spread.
    fixed = timer.timeit(number)
    # blocked_autorange: picks the number of runs so that one measurement takes
    # long enough for the clock, then repeats measurements until min_run_time
    # has passed. Several measurements give a median and an IQR.
    blocked = timer.blocked_autorange(min_run_time=0.1)
    # adaptive_autorange: keeps measuring until the IQR is below `threshold`
    # times the median (or max_run_time is reached): as long as needed, no longer.
    adaptive = timer.adaptive_autorange(threshold=0.1, min_run_time=0.01, max_run_time=0.5)
    return {
        "rows": [
            _measurement_row(f"timeit({number})", fixed),
            _measurement_row("blocked_autorange", blocked),
            _measurement_row("adaptive_autorange", adaptive),
        ],
        "repr": repr(blocked),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(timer_methods())
