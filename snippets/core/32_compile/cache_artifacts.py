"""Saving and reloading compile caches

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch._dynamo
import torch._inductor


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


def cache_artifacts(elements: int = 1000) -> dict[str, Any]:
    """save_cache_artifacts / load_cache_artifacts: carry compiled code to another process."""

    def f(x: torch.Tensor) -> torch.Tensor:
        return (torch.sin(x) ** 2 + torch.cos(x) ** 2).sum()

    x = torch.randn(elements, device=pick_device())
    try:
        start = time.perf_counter()
        torch.compile(f)(x)
        first = time.perf_counter() - start
        # Everything the caches collected in this process, as one bytes object.
        saved = torch.compiler.save_cache_artifacts()
        if saved is None:
            raise Unavailable("This build produced no cache artifacts to save.")
        blob, info = saved
        # reset() forgets the in-memory compiled code, as a new process would.
        torch.compiler.reset()
        loaded = torch.compiler.load_cache_artifacts(blob)
        start = time.perf_counter()
        out = torch.compile(f)(x)
        second = time.perf_counter() - start
    finally:
        torch.compiler.reset()
    return {
        "bytes": len(blob),
        "artifact kinds saved": {kind: len(keys) for kind, keys in info.artifacts.items()},
        "artifact kinds loaded": sorted(loaded.artifacts) if loaded else [],
        "seconds, first compile": first,
        "seconds, compile after loading artifacts": second,
        "result correct": bool(torch.allclose(out, f(x))),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(cache_artifacts())
