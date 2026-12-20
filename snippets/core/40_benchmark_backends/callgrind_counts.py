"""Callgrind: count instructions instead of seconds

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs torch.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

from torch.utils.benchmark import Timer


def callgrind_counts(number: int = 10, top: int = 8, run: bool = True) -> dict[str, Any]:
    """Run a statement under valgrind and count the CPU instructions it executes.

    Instruction counts are deterministic to within a fraction of a percent, so
    they detect a 1 % regression that wall-clock noise would hide. They say
    nothing about cache misses or parallel speed.
    """
    timer = Timer("x + 1", setup="x = torch.ones(4)")
    if not run:
        # Starting Python and torch inside valgrind takes most of a minute, so
        # the quick path only describes what the full run returns.
        return {
            "statement": "x + 1",
            "skipped": "pass run=True to start valgrind (about a minute)",
            "returns": "CallgrindStats: counts() and per-function stats()",
        }
    # collect_baseline=False skips a second valgrind run that measures the empty
    # statement; the Python interpreter overhead then stays in the numbers.
    # The result is a CallgrindStats object.
    stats = timer.collect_callgrind(number=number, collect_baseline=False)
    # stats() returns a FunctionCounts table: instructions per C++ function.
    # inclusive=False counts each function without the functions it calls.
    functions = stats.stats(inclusive=False)
    return {
        "statement": "x + 1",
        "type": type(stats).__name__,
        "instructions for all runs": stats.counts(),
        "instructions per run": stats.counts() // number,
        # denoise=True drops counts from the Python interpreter's dictionary
        # lookups, which jitter between runs.
        "instructions per run (denoise=True)": stats.counts(denoise=True) // number,
        "function table type": type(functions).__name__,
        "top functions": [
            # Entries read "file:function [library]"; the library path is dropped.
            {"instructions": count, "function": name.split(" [")[0][:100]}
            for count, name in list(functions)[:top]
        ],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(callgrind_counts())
