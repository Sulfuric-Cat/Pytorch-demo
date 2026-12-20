"""Allocated, reserved, cached: the memory statistics

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _mb(n_bytes: int) -> float:
    return round(n_bytes / 2**20, 3)


def memory_statistics(megabytes: int = 64) -> list[dict[str, Any]]:
    """Allocate and free a tensor and read the allocator's counters after each step.

    The caching allocator keeps freed blocks instead of returning them to the
    driver, because asking the driver is slow. That is why other tools (and
    get_memory_info) still show the memory as used after `del`: it is reserved,
    not allocated.
    """
    acc = torch.accelerator
    device = acc.current_accelerator()
    rows = []

    def snapshot(step: str) -> None:
        free, total = acc.get_memory_info()
        rows.append(
            {
                "step": step,
                "allocated MiB": _mb(acc.memory_allocated()),
                "reserved MiB": _mb(acc.memory_reserved()),
                "peak allocated MiB": _mb(acc.max_memory_allocated()),
                "device free MiB": _mb(free),
                "device total MiB": _mb(total),
            }
        )

    acc.empty_cache()
    # Peaks are "since the last reset": reset before the region you measure.
    acc.reset_peak_memory_stats()
    snapshot("start")
    x = torch.empty(megabytes * 2**20, dtype=torch.uint8, device=device)
    snapshot(f"after allocating {megabytes} MiB")
    del x
    snapshot("after del (cached, not returned)")
    # Hands unused cached blocks back to the driver. It does not free live
    # tensors and does not make your own process able to allocate more.
    acc.empty_cache()
    snapshot("after empty_cache()")
    # Pinned host memory has a cache of its own.
    acc.empty_host_cache()
    acc.reset_peak_memory_stats()
    snapshot("after reset_peak_memory_stats()")

    stats = acc.memory_stats()
    # The "accumulated" counters (total bytes ever allocated and freed) have
    # their own reset.
    acc.reset_accumulated_memory_stats()
    rows.append(
        {
            "step": f"memory_stats(): {len(stats)} counters",
            "allocated MiB": _mb(stats.get("allocated_bytes.all.current", 0)),
            "reserved MiB": _mb(stats.get("reserved_bytes.all.current", 0)),
            "peak allocated MiB": _mb(stats.get("allocated_bytes.all.peak", 0)),
            "device free MiB": None,
            "device total MiB": None,
        }
    )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(memory_statistics())
