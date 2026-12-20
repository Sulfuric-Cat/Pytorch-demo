"""Moving tensors between devices

From torch-tour core/01, Tensor creation, dtypes and devices. Runs on its own; needs torch.

Generated from src/torch_tour/core/t01_tensor_creation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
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


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def device_roundtrip(megabytes: int = 16, device: str = "auto") -> dict[str, Any]:
    """Time a copy to the chosen device and back.

    On a CPU-only machine source and target are the same device, and `.to` then
    returns the very same tensor without copying; the demo reports that too.
    """
    target = pick_device(device)
    x = torch.zeros(megabytes * 1024 * 1024 // 4, dtype=torch.float32)

    start = time.perf_counter()
    y = x.to(target)
    if target.type != "cpu":
        # Accelerator calls return before the work is done. Without waiting for
        # the device, the timer would stop too early.
        torch.accelerator.synchronize()
    to_seconds = time.perf_counter() - start

    start = time.perf_counter()
    z = y.to("cpu")
    back_seconds = time.perf_counter() - start

    return {
        "target device": str(target),
        "megabytes": megabytes,
        "to(target) seconds": to_seconds,
        "back to cpu seconds": back_seconds,
        "to() returned the same object": y is x,  # True when no move was needed
        "round trip is exact": bool(torch.equal(x, z)),
        # .to can move and cast in one call.
        "x.to(target, dtype=float16).dtype": _name(x[:4].to(target, dtype=torch.float16).dtype),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(device_roundtrip())
