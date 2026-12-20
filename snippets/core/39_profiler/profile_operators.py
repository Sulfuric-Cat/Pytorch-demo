"""profile and record_function: a table of operators

From torch-tour core/39, Profiler. Runs on its own; needs torch.

Generated from src/torch_tour/core/t39_profiler.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function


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


def profile_operators(
    batch: int = 8, size: int = 32, sort_by: str = "self_cpu_time_total", top: int = 10
) -> dict[str, Any]:
    """Profile one forward and backward pass and aggregate the events by operator name.

    "Self" time excludes the operators an operator calls, so it answers "where is
    the time really spent". "Total" time includes children and answers "what does
    this call cost me".
    """
    device = pick_device()
    model = _cnn().to(device)
    x = torch.randn(batch, 3, size, size, device=device)
    # Run once before profiling. The first call pays one-off costs (thread pool
    # start, lazy library initialization) that would otherwise top the table.
    model(x)

    with profile(activities=_activities()) as prof:
        # record_function adds a named range to the trace, so the table and the
        # timeline show your own phases next to the aten:: operators.
        with record_function("forward"):
            loss = model(x).sum()
        with record_function("backward"):
            loss.backward()

    averages = prof.key_averages()
    total = averages.self_cpu_time_total
    rows = [
        {
            "name": e.key,
            "calls": e.count,
            "self CPU ms": _ms(e.self_cpu_time_total),
            "total CPU ms": _ms(e.cpu_time_total),
            "self CPU %": round(100 * e.self_cpu_time_total / total, 1),
            # Accelerator time is recorded separately; it stays 0 on a CPU-only machine.
            "self device ms": _ms(e.self_device_time_total),
        }
        for e in sorted(averages, key=lambda e: -getattr(e, sort_by))[:top]
    ]
    return {
        "device": str(device),
        "activities": [a.name for a in _activities()],
        "kineto_available": torch.profiler.kineto_available(),
        "events recorded": len(prof.events()),
        "distinct operators": len(averages),
        "rows": rows,
        # The same data as the text table most tutorials print.
        "table": averages.table(sort_by=sort_by, row_limit=top, max_name_column_width=40),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(profile_operators())
