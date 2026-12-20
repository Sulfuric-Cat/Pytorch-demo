"""Pinned memory and non_blocking transfers

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch


def _ask(call: Callable[[], Any]) -> str:
    """The result of a query, or the error it raises, as text. Lets one table show
    both what an accelerator machine reports and how a CPU machine refuses."""
    try:
        return str(call())
    except Exception as err:
        first = str(err).strip().splitlines()[0] if str(err).strip() else ""
        return f"{type(err).__name__}: {first[:90]}"


def pinned_memory(megabytes: int = 64) -> dict[str, Any]:
    """Page-locked host memory lets a copy to the device run in the background.

    Ordinary (pageable) memory may be moved by the operating system, so the
    driver must first copy it to a staging area. Pinned memory can be handed to
    the device directly, and with non_blocking=True the call returns at once.
    """
    x = torch.zeros(megabytes * 2**18, dtype=torch.float32)  # 4 bytes each
    out: dict[str, Any] = {"x.is_pinned()": x.is_pinned()}
    if not torch.accelerator.is_available():
        # Pinning is done by the accelerator's host allocator, so there is
        # nothing to pin for without one. The rest of the demo needs a device.
        out["x.pin_memory() without an accelerator"] = _ask(x.pin_memory)
        out["note"] = "DataLoader(pin_memory=True) is likewise ignored on a CPU-only machine"
        return out

    device = torch.accelerator.current_accelerator()
    pinned = x.pin_memory()
    out["x.pin_memory().is_pinned()"] = pinned.is_pinned()

    def seconds(source: torch.Tensor, non_blocking: bool) -> tuple[float, float]:
        torch.accelerator.synchronize()
        start = time.perf_counter()
        moved = source.to(device, non_blocking=non_blocking)
        returned = time.perf_counter() - start
        # The copy is only known to be finished after a synchronize.
        torch.accelerator.synchronize()
        del moved
        return returned, time.perf_counter() - start

    for name, source, flag in (
        ("pageable, blocking", x, False),
        ("pinned, blocking", pinned, False),
        ("pinned, non_blocking", pinned, True),
    ):
        returned, finished = seconds(source, flag)
        out[f"{name}: call returned after ms"] = round(returned * 1e3, 3)
        out[f"{name}: copy finished after ms"] = round(finished * 1e3, 3)
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(pinned_memory())
