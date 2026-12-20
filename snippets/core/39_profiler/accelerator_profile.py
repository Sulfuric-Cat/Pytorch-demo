"""Profiling an accelerator

From torch-tour core/39, Profiler. Runs on its own; needs torch.

Generated from src/torch_tour/core/t39_profiler.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile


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


def _cnn(width: int = 8) -> nn.Sequential:
    """A CNN small enough to profile in milliseconds, with one layer of each common kind."""
    return nn.Sequential(
        nn.Conv2d(3, width, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(width, 2 * width, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(2 * width, 10),
    )


def _activities() -> list[ProfilerActivity]:
    # Ask what this build can record instead of hardcoding CUDA: the set holds
    # CPU everywhere and adds CUDA or XPU only where that backend exists.
    return sorted(torch.profiler.supported_activities(), key=lambda a: a.value)


def _ms(microseconds: float) -> float:
    return round(microseconds / 1000, 4)


def accelerator_profile(batch: int = 32, size: int = 64, top: int = 8) -> list[dict[str, Any]]:
    """Record device kernels next to the CPU operators that launched them.

    Accelerator work is asynchronous: the CPU-side operator returns as soon as the
    kernel is queued. Only the device activity shows how long the kernel ran,
    which is why sorting by CPU time misleads on a GPU.
    """
    device = pick_device()
    model = _cnn(32).to(device)
    x = torch.randn(batch, 3, size, size, device=device)
    model(x)  # the first call compiles or selects kernels; keep that out of the trace
    with profile(activities=_activities()) as prof:
        model(x).sum().backward()
        # Wait for queued kernels, or the profile ends before they have run.
        torch.accelerator.synchronize()
    ranked = sorted(prof.key_averages(), key=lambda e: -e.self_device_time_total)
    return [
        {
            "name": e.key,
            "calls": e.count,
            "self CPU ms": _ms(e.self_cpu_time_total),
            "self device ms": _ms(e.self_device_time_total),
        }
        for e in ranked[:top]
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(accelerator_profile())
