"""Compare: a table of measurements

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs torch.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import re
from typing import Any

import torch
from torch.utils.benchmark import Compare, Timer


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


def compare_table(small: int = 32, large: int = 256, colorize: bool = False) -> dict[str, Any]:
    """Collect measurements of several statements and sizes into one table.

    Compare groups by the metadata given to each Timer: `label` is the table,
    `sub_label` the row, `description` the column and `num_threads` the block.
    """
    results = []
    statements = {"x @ x": "x @ x", "einsum": "torch.einsum('ij,jk->ik', x, x)"}
    for n in (small, large):
        x = torch.randn(n, n)
        for threads in (1, 2):
            for description, stmt in statements.items():
                timer = Timer(
                    stmt,
                    globals={"torch": torch, "x": x},
                    label="matrix product",
                    sub_label=f"n={n}",
                    description=description,
                    num_threads=threads,
                )
                results.append(timer.blocked_autorange(min_run_time=0.02))

    compare = Compare(results)
    # Print only the digits the measurement supports: a noisy timing shown with
    # six digits suggests a precision that is not there.
    compare.trim_significant_figures()
    if colorize:
        # Marks the best and worst entries with ANSI colors (per column by
        # default); meant for a terminal, where print() is what you would call.
        compare.colorize()
    text = str(compare)
    return {
        # The escape codes are removed for display outside a terminal.
        "table": re.sub(r"\x1b\[[0-9;]*m", "", text),
        "contains ANSI color codes": "\x1b[" in text,
        "rows": [
            _measurement_row(f"{m.description}, {m.task_spec.sub_label}, {m.num_threads} thr", m)
            for m in results
        ],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(compare_table())
