"""torch.Stream and torch.Event

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch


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


def _ask(call: Callable[[], Any]) -> str:
    """The result of a query, or the error it raises, as text. Lets one table show
    both what an accelerator machine reports and how a CPU machine refuses."""
    try:
        return str(call())
    except Exception as err:
        first = str(err).strip().splitlines()[0] if str(err).strip() else ""
        return f"{type(err).__name__}: {first[:90]}"


def streams_and_events(size: int = 256) -> dict[str, Any]:
    """Device-agnostic streams and events, on whatever device this machine has.

    A stream is an ordered queue of device work; an event is a marker in a queue.
    Together they let you wait for exactly the work you care about and time it
    on the device's clock. On the CPU there is nothing to queue, so the stream
    is always idle and recording an event is refused.
    """
    device = pick_device()
    x = torch.randn(size, size, device=device)
    stream = torch.Stream(device)
    out: dict[str, Any] = {"device": str(device), "stream": repr(stream)}

    if device.type == "cpu":
        with stream:
            x @ x
        out["stream.query() (all work done)"] = stream.query()
        out["stream.synchronize()"] = str(stream.synchronize())
        out["stream.record_event()"] = _ask(stream.record_event)
        out["torch.Event()"] = repr(torch.Event(device))
        return out

    # enable_timing makes the event keep a device timestamp. The two events
    # bracket the matmul in the stream's own order, so the difference is the
    # time the device spent, without waiting on the host in between.
    start = torch.Event(device, enable_timing=True)
    end = torch.Event(device, enable_timing=True)
    with stream:
        # Inside the block, operations are queued on this stream.
        stream.record_event(start)
        y = x @ x
        stream.record_event(end)
    out["stream.query() right after queuing"] = stream.query()
    # Block the host until the event has been reached on the device.
    end.synchronize()
    out["end.query() after end.synchronize()"] = end.query()
    out["device milliseconds between the events"] = round(start.elapsed_time(end), 4)
    # Make later work on the default stream wait for this stream's results.
    torch.accelerator.current_stream().wait_stream(stream)
    out["result is finite"] = bool(torch.isfinite(y).all())
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(streams_and_events())
