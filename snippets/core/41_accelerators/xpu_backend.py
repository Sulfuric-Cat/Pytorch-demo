"""torch.xpu: Intel GPUs

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _mb(n_bytes: int) -> float:
    return round(n_bytes / 2**20, 3)


def xpu_backend(megabytes: int = 16) -> dict[str, Any]:
    """Device and memory queries of the XPU backend, which mirrors torch.cuda."""
    xpu = torch.xpu
    index = xpu.current_device()
    props = xpu.get_device_properties(index)
    x = torch.empty(megabytes * 2**20, dtype=torch.uint8, device="xpu")
    # XPU queues work like CUDA does: wait before reading memory numbers.
    xpu.synchronize()
    free, total = xpu.mem_get_info(index)
    out = {
        "device_count()": xpu.device_count(),
        "current_device()": index,
        "get_device_name()": xpu.get_device_name(index),
        "properties": str(props)[:300],
        "memory_allocated MiB": _mb(xpu.memory_allocated()),
        "memory_reserved MiB": _mb(xpu.memory_reserved()),
        "free MiB": _mb(free),
        "total MiB": _mb(total),
    }
    del x
    xpu.empty_cache()
    out["memory_reserved MiB after empty_cache"] = _mb(xpu.memory_reserved())
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(xpu_backend())
