"""torch.cuda: the allocator in detail

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def _mb(n_bytes: int) -> float:
    return round(n_bytes / 2**20, 3)


def cuda_memory(megabytes: int = 32) -> dict[str, Any]:
    """memory_summary, memory_snapshot and the out-of-memory exception."""
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        keep = torch.empty(megabytes * 2**20, dtype=torch.uint8, device=device)
        scratch = torch.empty(megabytes * 2**20, dtype=torch.uint8, device=device)
    except torch.cuda.OutOfMemoryError as err:
        # The exception to catch when a batch may not fit. After catching it,
        # drop references and call empty_cache() before retrying smaller.
        raise Unavailable(f"The GPU has no room for this demo: {str(err)[:100]}") from err
    del scratch
    stats = torch.cuda.memory_stats()
    # One entry per segment the allocator obtained from the driver, each with
    # its blocks and whether they are in use: the raw data behind the summary.
    snapshot = torch.cuda.memory_snapshot()
    out = {
        "memory_allocated MiB": _mb(torch.cuda.memory_allocated()),
        "memory_reserved MiB": _mb(torch.cuda.memory_reserved()),
        "max_memory_allocated MiB": _mb(torch.cuda.max_memory_allocated()),
        # Reserved but unallocated memory is what fragmentation looks like.
        "cached and unused MiB": _mb(torch.cuda.memory_reserved() - torch.cuda.memory_allocated()),
        "allocation requests so far": stats.get("allocation.all.allocated"),
        "segments in memory_snapshot()": len(snapshot),
        "memory_summary()": torch.cuda.memory_summary(abbreviated=True),
    }
    del keep
    torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(cuda_memory())
