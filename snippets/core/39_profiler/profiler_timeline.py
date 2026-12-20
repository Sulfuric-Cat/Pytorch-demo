"""Timeline: nested events over time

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


def profiler_timeline(
    batch: int = 8, size: int = 32, max_depth: int = 4, modules: bool = True
) -> dict[str, Any]:
    """Every recorded event with its start, duration and nesting depth.

    This is the data behind a trace viewer: each event is a bar, and the bars of
    the events it calls sit one row below it.
    """
    device = pick_device()
    model = _cnn().to(device)
    x = torch.randn(batch, 3, size, size, device=device)
    model(x)  # warm up, as above

    # with_stack=True also records Python calls, among them one event per
    # nn.Module call ("nn.Module: Conv2d_0"). That is what ties an aten::
    # operator back to the layer of the model that ran it.
    with profile(activities=_activities(), with_stack=modules) as prof:
        with record_function("forward"):
            loss = model(x).sum()
        with record_function("backward"):
            loss.backward()

    def shown(e: Any) -> bool:
        # Plain Python frames (module.py, container.py, ...) would bury the
        # picture in rows; only the nn.Module events among them are kept.
        return e.name != "[memory]" and (
            not e.is_python_function or e.name.startswith("nn.Module: ")
        )

    events = []
    kept = [e for e in prof.events() if shown(e)]
    origin = min(e.time_range.start for e in kept)
    for e in kept:
        # The profiler links each event to the event that was running when it
        # started; counting the kept ancestors gives the row to draw it in.
        depth, parent = 0, e.cpu_parent
        while parent is not None:
            depth, parent = depth + shown(parent), parent.cpu_parent
        if depth > max_depth:
            continue
        if e.is_user_annotation:
            kind = "label"
        elif e.name.startswith("nn.Module: "):
            kind = "module"
        elif e.name.startswith("aten::"):
            kind = "operator"
        else:
            kind = "autograd"  # backward nodes such as AddmmBackward0
        name = e.name.removeprefix("nn.Module: ")
        events.append(
            {
                "name": name.replace("autograd::engine::evaluate_function: ", "eval "),
                "start ms": _ms(e.time_range.start - origin),
                "duration ms": _ms(e.time_range.end - e.time_range.start),
                "depth": depth,
                "kind": kind,
                "thread": e.thread,
            }
        )
    return {
        "events": events,
        "events recorded": len(prof.events()),
        "events shown": len(events),
        "threads": sorted({e["thread"] for e in events}),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(profiler_timeline())
