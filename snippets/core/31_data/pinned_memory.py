"""Pinned memory and non_blocking copies

From torch-tour core/31, Datasets and DataLoader. Runs on its own; needs torch.

Generated from src/torch_tour/core/t31_data.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def pick_device(prefer: str | None = None) -> torch.device:
    """Best device for a demo.

    `torch.accelerator` is the device-agnostic API: it reports whichever of
    cuda / mps / xpu / mtia this build and machine support, so the same code
    runs everywhere without an if-chain over backends.
    """
    if prefer and prefer != "auto":
        device = torch.device(prefer)
        if device.type != "cpu" and not _device_usable(device.type):
            raise Unavailable(
                f"Device {prefer!r} is not available on this machine.",
                "Choose 'auto' or 'cpu'.",
            )
        return device
    if torch.accelerator.is_available():
        return torch.accelerator.current_accelerator()  # type: ignore[return-value]
    return torch.device("cpu")


def _device_usable(kind: str) -> bool:
    if kind == "cuda":
        return torch.cuda.is_available()
    if kind == "mps":
        return torch.backends.mps.is_available()
    if kind == "xpu":
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    return acc is not None and acc.type == kind


def pinned_memory(megabytes: int = 16) -> dict[str, Any]:
    """Page-locked host memory lets the accelerator copy asynchronously, by DMA.

    `pin_memory=True` makes the DataLoader copy each batch into pinned memory
    (in a background thread when there are workers), and `.to(device, non_blocking=True)` can then
    return before the copy is done, overlapping it with compute. Pinning only
    means something with an accelerator; on a CPU-only machine the
    DataLoader warns and skips it.
    """
    n = megabytes * 2**20 // 4
    # Four rows of float32 adding up to `megabytes`, fetched as one batch.
    dataset = TensorDataset(torch.zeros(4, n // 4))
    out: dict[str, Any] = {"accelerator": torch.accelerator.is_available()}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        batch = next(iter(DataLoader(dataset, batch_size=4, pin_memory=True)))[0]
    out["DataLoader warning"] = str(caught[0].message) if caught else "none"
    out["batch.is_pinned()"] = batch.is_pinned()
    if not torch.accelerator.is_available():
        out["note"] = (
            "No accelerator here: nothing can be pinned (Tensor.pin_memory() raises) and "
            "the copy timings below need a GPU, MPS or XPU device."
        )
        return out
    device = pick_device()
    pageable = torch.randn(n)
    pinned = pageable.pin_memory()

    def copy_seconds(source: torch.Tensor, non_blocking: bool) -> tuple[float, float]:
        # Two times: when .to() returned, and when the copy really finished.
        # With non_blocking from pinned memory the first is typically shorter.
        torch.accelerator.synchronize()
        start = time.perf_counter()
        target = source.to(device, non_blocking=non_blocking)
        returned = time.perf_counter() - start
        torch.accelerator.synchronize()
        del target
        return returned, time.perf_counter() - start

    for name, source in (("pageable", pageable), ("pinned", pinned)):
        for non_blocking in (False, True):
            returned, done = copy_seconds(source, non_blocking)
            key = f"{name}, non_blocking={non_blocking}"
            out[f"{key}: call returned after (s, reported only)"] = returned
            out[f"{key}: copy finished after (s, reported only)"] = done
    out["pinned.is_pinned()"] = pinned.is_pinned()
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(pinned_memory())
