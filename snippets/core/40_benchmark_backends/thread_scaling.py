"""Matmul speed against thread count

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs torch.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import os

import torch
from torch.utils.benchmark import Timer


def _us(seconds: float) -> float:
    return round(seconds * 1e6, 3)


def thread_scaling(size: int = 384, max_threads: int = 4, min_run_time: float = 0.05) -> dict:
    """Time one matrix product on 1..max_threads intra-op threads.

    More threads help only while each has enough work and a free core: small
    tensors get slower with threads, and on a machine whose cores are busy with
    other jobs more threads can be slower than one.
    """
    x = torch.randn(size, size)
    before = torch.get_num_threads()
    limit = max(1, min(max_threads, os.cpu_count() or 1))
    rows = []
    try:
        for threads in range(1, limit + 1):
            # Timer(num_threads=...) sets the count for the measurement and
            # restores it afterwards; the finally below is a second safety net.
            timer = Timer("x @ x", globals={"x": x}, num_threads=threads)
            m = timer.blocked_autorange(min_run_time=min_run_time)
            rows.append({"threads": threads, "median us": _us(m.median), "iqr us": _us(m.iqr)})
    finally:
        torch.set_num_threads(before)
    base = rows[0]["median us"]
    for row in rows:
        row["speedup over 1 thread"] = round(base / row["median us"], 2)
    return {"size": size, "rows": rows, "threads after the demo": torch.get_num_threads()}


if __name__ == "__main__":
    from pprint import pprint

    pprint(thread_scaling())
