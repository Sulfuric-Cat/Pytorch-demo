"""torch.mps: Apple silicon

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _mb(n_bytes: int) -> float:
    return round(n_bytes / 2**20, 3)


def mps_backend(megabytes: int = 16) -> dict[str, Any]:
    """Memory queries, the signpost profiler and a custom Metal shader."""
    mps = torch.mps
    mps.manual_seed(0)
    x = torch.rand(megabytes * 2**18, device="mps")
    out = {
        "device_count()": mps.device_count(),
        # Memory held by tensors, versus everything Metal allocated for the
        # process (which includes cached buffers).
        "current_allocated_memory MiB": _mb(mps.current_allocated_memory()),
        "driver_allocated_memory MiB": _mb(mps.driver_allocated_memory()),
        "recommended_max_memory MiB": _mb(mps.recommended_max_memory()),
    }
    # Emits OS signposts that Instruments shows on a timeline; nothing comes
    # back to Python.
    with mps.profiler.profile(mode="interval", wait_until_completed=False):
        total = x.sum()
    # MPS runs asynchronously too: wait before reading the clock or freeing.
    mps.synchronize()
    out["sum is finite"] = bool(torch.isfinite(total))

    # compile_shader builds Metal compute kernels from source and exposes each
    # kernel as a method.
    library = mps.compile_shader(
        "kernel void full(device float* out, constant float& val, "
        "uint idx [[thread_position_in_grid]]) { out[idx] = val; }"
    )
    filled = torch.zeros(16, device="mps")
    library.full(filled, 3.5)
    out["shader filled the tensor with 3.5"] = bool((filled == 3.5).all())
    del x
    mps.empty_cache()
    out["driver_allocated_memory MiB after empty_cache"] = _mb(mps.driver_allocated_memory())
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(mps_backend())
