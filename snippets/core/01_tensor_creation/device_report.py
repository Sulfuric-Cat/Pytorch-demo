"""Devices: where tensors live

From torch-tour core/01, Tensor creation, dtypes and devices. Runs on its own; needs torch.

Generated from src/torch_tour/core/t01_tensor_creation.py by tools/snippets.py. Edit that file, not this one.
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


def device_report() -> dict[str, Any]:
    """What devices this machine offers, asked through the device-agnostic API."""
    has_acc = torch.accelerator.is_available()
    acc = torch.accelerator.current_accelerator() if has_acc else None
    device = pick_device()
    t = torch.zeros(2, device=device)
    try:
        # Factory functions create on the default device when none is given.
        # It is process-wide state, so it is set back straight away.
        torch.set_default_device(device)
        default_placement = str(torch.zeros(2).device)
    finally:
        torch.set_default_device("cpu")
    gpu1 = torch.device("cuda:1")
    return {
        "torch.accelerator.is_available()": has_acc,
        "torch.accelerator.current_accelerator()": str(acc),
        "torch.accelerator.device_count()": torch.accelerator.device_count(),
        "device picked for demos": str(device),
        "torch.zeros(2, device=device).device": str(t.device),
        "after set_default_device(device): torch.zeros(2).device": default_placement,
        "t.is_cuda": t.is_cuda,
        # The module that implements a device, e.g. torch.cuda or torch.cpu.
        "torch.get_device_module(device)": torch.get_device_module(device).__name__,
        # A torch.device is a (type, index) pair; the index is optional.
        # Building a device object needs no GPU; only placing a tensor on it does.
        "torch.device('cuda:1')": repr(gpu1),
        "torch.device('cuda', 1) == torch.device('cuda:1')": torch.device("cuda", 1) == gpu1,
        "built with CUDA": torch.backends.cuda.is_built(),
        "built with MPS": torch.backends.mps.is_built(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(device_report())
