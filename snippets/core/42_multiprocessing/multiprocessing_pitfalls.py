"""Pitfalls: threads times processes, and others

From torch-tour core/42, Multiprocessing and futures. Runs on its own; needs torch.

Generated from src/torch_tour/core/t42_multiprocessing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.multiprocessing as mp


def multiprocessing_pitfalls(processes: int = 4) -> list[dict[str, Any]]:
    """The mistakes that make multiprocess torch code slow, stuck or wrong."""
    threads = torch.get_num_threads()
    cores = os.cpu_count() or 1
    return [
        {
            "pitfall": "oversubscription",
            # Computed for this machine: what `processes` workers would start.
            "here": f"{processes} processes x {threads} threads = {processes * threads} "
            f"threads on {cores} cores",
            "fix": "torch.set_num_threads(1) at the start of every worker",
        },
        {
            "pitfall": "fork after CUDA was initialized",
            "here": f"CUDA initialized in this process: {torch.cuda.is_initialized()}",
            "fix": "use the spawn (or forkserver) context",
        },
        {
            "pitfall": "worker function defined inside a function or notebook cell",
            "here": "spawn pickles the function by module and name",
            "fix": "define workers at the top level of an importable module",
        },
        {
            "pitfall": "joining before draining a queue",
            "here": "a child blocks at exit until its queued items are consumed",
            "fix": "read everything from the queue first, then join with a timeout",
        },
        {
            "pitfall": "too many open files",
            "here": f"sharing strategy: {mp.get_sharing_strategy()}",
            "fix": "send fewer, larger tensors; raise `ulimit -n`; or use file_system",
        },
        {
            "pitfall": "sender frees a CUDA tensor the receiver still uses",
            "here": "CUDA tensors are reference counted across processes by the sender",
            "fix": "keep the tensor alive in the sender until the receiver is done",
        },
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(multiprocessing_pitfalls())
