"""Selecting a device and a stream

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def device_index_and_stream() -> dict[str, Any]:
    """The current device index and current stream are per-thread settings."""
    acc = torch.accelerator
    before = acc.current_device_index()
    last = acc.device_count() - 1
    out: dict[str, Any] = {"device_count()": acc.device_count(), "current index": before}
    # The context manager switches for a block and switches back, which keeps a
    # helper function from changing the device of its caller.
    with acc.device_index(last):
        out[f"inside device_index({last})"] = acc.current_device_index()
        out["a tensor created with device=<type> lands on"] = str(
            torch.zeros(1, device=acc.current_accelerator()).device
        )
    try:
        # set_device_index is the permanent form. Prefer passing device= to
        # each call; a global current device is easy to lose track of.
        acc.set_device_index(last)
        out[f"after set_device_index({last})"] = acc.current_device_index()
    finally:
        acc.set_device_index(before)

    default = acc.current_stream()
    side = torch.Stream(acc.current_accelerator())
    try:
        acc.set_stream(side)
        out["stream after set_stream(new)"] = repr(acc.current_stream())
    finally:
        acc.set_stream(default)
    out["restored index"] = acc.current_device_index()
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(device_index_and_stream())
