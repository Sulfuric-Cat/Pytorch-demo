"""Start methods: spawn, fork, forkserver

From torch-tour core/42, Multiprocessing and futures. Runs on its own; needs torch.

Generated from src/torch_tour/core/t42_multiprocessing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch.multiprocessing as mp


def start_methods() -> list[dict[str, Any]]:
    """What each way of starting a process copies, and why this project always uses spawn."""
    available = mp.get_all_start_methods()
    # A context is a multiprocessing module bound to one start method. Using a
    # context instead of set_start_method() leaves the global default alone, so
    # libraries with other needs are not affected.
    spawn_context = mp.get_context("spawn")
    rows = [
        {
            "method": "spawn",
            "child starts as": "a fresh interpreter that imports your module",
            "needs": "top-level worker functions, picklable arguments, a __main__ guard",
            "with CUDA": "safe: the child initializes CUDA itself",
            "platforms": "all (the only one on Windows, default on macOS)",
        },
        {
            "method": "fork",
            "child starts as": "a copy of the parent's memory at that instant",
            "needs": "nothing, which is why it is tempting",
            # The CUDA runtime keeps state (threads, driver handles) that does
            # not survive a fork: a forked child that touches CUDA after the
            # parent initialized it fails with "Cannot re-initialize CUDA in
            # forked subprocess". Locks held by other threads are copied locked.
            "with CUDA": "broken once the parent has initialized CUDA",
            "platforms": "POSIX only",
        },
        {
            "method": "forkserver",
            "child starts as": "a fork of a small clean server process",
            "needs": "the same as spawn",
            "with CUDA": "safe: the server never touched CUDA",
            "platforms": "POSIX only (Python's default on Linux since 3.14)",
        },
    ]
    for row in rows:
        row["available here"] = row["method"] in available
    rows[0]["context type"] = type(spawn_context).__name__
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(start_methods())
