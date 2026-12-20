"""Memory profiling: which operators allocate

From torch-tour core/39, Profiler. Runs on its own; needs torch.

Generated from src/torch_tour/core/t39_profiler.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile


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


def _ms(microseconds: float) -> float:
    return round(microseconds / 1000, 4)


def memory_profile(
    batch: int = 8, size: int = 32, no_grad: bool = False, top: int = 8
) -> dict[str, Any]:
    """profile_memory=True attributes every allocation and release to an event.

    The curve built from those events shows something a table cannot: while
    gradients are enabled, the autograd graph keeps the activations that the
    backward pass needs until the output is dropped. Under no_grad each one is
    released as soon as the next layer has consumed it, so the peak is lower.
    """
    model = _cnn()
    x = torch.randn(batch, 3, size, size)
    model(x)

    # CPU activity only: the numbers below are the CPU allocator's. On an
    # accelerator the same fields exist as *_device_memory_usage.
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        with torch.set_grad_enabled(not no_grad):
            out = model(x)
        # Dropping the last reference releases the output and, with it, the
        # graph and everything the graph saved for the backward pass.
        del out

    averages = prof.key_averages()
    ranked = sorted(averages, key=lambda e: -abs(e.self_cpu_memory_usage))
    rows = [
        {
            "name": e.key,
            "calls": e.count,
            # Self: bytes allocated minus bytes released by this operator itself.
            # Releases that happen between operators are listed as "[memory]".
            "self CPU bytes": e.self_cpu_memory_usage,
            # Total: including the operators it called.
            "total CPU bytes": e.cpu_memory_usage,
        }
        for e in ranked[:top]
        if e.self_cpu_memory_usage != 0
    ]
    # A running sum over the events in time order gives the memory the profiled
    # region holds at each moment, and its peak.
    timeline, live = [], 0
    changes = [e for e in prof.events() if e.self_cpu_memory_usage != 0]
    origin = min(e.time_range.start for e in prof.events())
    for e in sorted(changes, key=lambda e: e.time_range.start):
        live += e.self_cpu_memory_usage
        timeline.append(
            {
                "ms": _ms(e.time_range.start - origin),
                "event": e.name,
                "change bytes": e.self_cpu_memory_usage,
                "live bytes": live,
            }
        )
    return {
        "rows": rows,
        "timeline": timeline,
        "peak live bytes": max((p["live bytes"] for p in timeline), default=0),
        "live bytes at the end": live,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(memory_profile())
