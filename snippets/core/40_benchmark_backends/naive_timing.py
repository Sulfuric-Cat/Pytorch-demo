"""Why a time.perf_counter loop misleads

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs torch.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import statistics
import time
from typing import Any

import torch
from torch.utils.benchmark import Timer


def _us(seconds: float) -> float:
    return round(seconds * 1e6, 3)


def naive_timing(size: int = 256, repeats: int = 20) -> dict[str, Any]:
    """Time a matrix product the naive way and with Timer, and compare what each reports.

    The naive loop mixes three things into one number: one-off costs of the first
    call, however many threads happen to be configured, and the noise of single
    runs. Timer separates them.
    """
    x = torch.randn(size, size)
    laps = []
    for _ in range(repeats):
        start = time.perf_counter()
        x @ x
        laps.append(time.perf_counter() - start)

    # Timer runs the statement once before measuring (warm-up), averages many
    # runs per measurement, and pins the thread count: 1 unless told otherwise,
    # so results from machines with different core counts can be compared.
    one = Timer("x @ x", globals={"x": x}).blocked_autorange(min_run_time=0.05)
    threads = torch.get_num_threads()
    many = Timer("x @ x", globals={"x": x}, num_threads=threads).blocked_autorange(
        min_run_time=0.05
    )
    return {
        "naive: first call us": _us(laps[0]),
        "naive: median of the rest us": _us(statistics.median(laps[1:])),
        "naive: slowest / fastest": round(max(laps) / min(laps), 1),
        "naive loop ran on threads": threads,
        "Timer, 1 thread: median us": _us(one.median),
        f"Timer, {threads} threads: median us": _us(many.median),
        "Timer runs per measurement": one.number_per_run,
        # On an accelerator a naive loop is wrong in a fourth way: calls return
        # before the device finishes. Timer synchronizes CUDA for you.
        "on CUDA": "Timer calls torch.cuda.synchronize(); a naive loop must do it itself",
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(naive_timing())
