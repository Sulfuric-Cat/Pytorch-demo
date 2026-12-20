"""Thread settings: intra-op and inter-op

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs torch.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import os
from typing import Any

import torch


def thread_settings() -> dict[str, Any]:
    """Read the two thread pools and change the one that may be changed."""
    before = torch.get_num_threads()
    try:
        # Intra-op threads split one operator (a large matmul, a convolution)
        # across cores. Lowering the count is the cure for oversubscription when
        # several processes (DataLoader workers, Hogwild) each bring a pool.
        torch.set_num_threads(1)
        during = torch.get_num_threads()
    finally:
        # Process-wide state: put it back so that later demos are not slowed down.
        torch.set_num_threads(before)
    return {
        "os.cpu_count()": os.cpu_count(),
        "torch.get_num_threads()  (intra-op)": before,
        "after torch.set_num_threads(1)": during,
        "restored to": torch.get_num_threads(),
        # Inter-op threads run independent operators side by side (forked tasks
        # of the TorchScript interpreter, torch.futures).
        "torch.get_num_interop_threads()  (inter-op)": torch.get_num_interop_threads(),
        # Not called here on purpose: it can be set only once, before any
        # inter-op work has started, and raises afterwards. Set it at the very
        # top of a program or not at all.
        "torch.set_num_interop_threads(n)": "once per process, before parallel work starts",
        "environment": "OMP_NUM_THREADS / MKL_NUM_THREADS set the default before torch loads",
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(thread_settings())
