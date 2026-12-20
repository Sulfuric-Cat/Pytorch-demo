"""torch.cpu: the same interface for the CPU

From torch-tour core/41, Accelerators and device memory. Runs on its own; needs torch.

Generated from src/torch_tour/core/t41_accelerators.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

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


def cpu_module() -> dict[str, Any]:
    """torch.cpu mirrors the device modules so that generic code needs no special case.

    Its streams and events do nothing, because CPU operators are synchronous. They
    exist so that `torch.get_device_module(device).synchronize()` works for any
    device, including "cpu".
    """
    cpu = torch.cpu
    stream, event = cpu.Stream(), cpu.Event()
    # On the CPU "selecting a stream" changes nothing; the context manager is a
    # StreamContext, exactly like the one torch.cuda.stream returns.
    with cpu.stream(stream) as selected:
        inside = type(cpu.current_stream()).__name__
    event.record(stream)
    stream.wait_event(event)
    return {
        "torch.cpu.is_available()": cpu.is_available(),
        # One CPU device, however many cores it has.
        "torch.cpu.device_count()": cpu.device_count(),
        "torch.cpu.current_device()": cpu.current_device(),
        "torch.cpu.is_initialized()": cpu.is_initialized(),
        "torch.cpu.set_device('cpu')": str(cpu.set_device("cpu")),
        "torch.cpu.synchronize()": str(cpu.synchronize()),
        "with torch.cpu.stream(s): current_stream()": inside,
        "the with-block yields": str(selected),
        "type(torch.cpu.StreamContext(s))": type(cpu.StreamContext(stream)).__name__,
        "event.query() (always done)": event.query(),
        "torch.get_device_module('cpu')": torch.get_device_module("cpu").__name__,
        "torch.get_device_module(pick_device())": torch.get_device_module(pick_device()).__name__,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(cpu_module())
