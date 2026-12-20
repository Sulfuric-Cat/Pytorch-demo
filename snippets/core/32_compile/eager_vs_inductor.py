"""Eager versus inductor

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch._dynamo
import torch._inductor
from torch import nn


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


def _numeric(x: torch.Tensor) -> torch.Tensor:
    """A chain of pointwise operations: the kind of code where fusing helps most."""
    y = torch.sin(x) ** 2 + torch.cos(x) ** 2
    for _ in range(4):
        y = torch.tanh(y * 1.01 + 0.1) - torch.sigmoid(x)
    return y


def _mlp(width: int = 256) -> nn.Module:
    return nn.Sequential(
        nn.Linear(width, 2 * width),
        nn.GELU(),
        nn.Linear(2 * width, 2 * width),
        nn.GELU(),
        nn.Linear(2 * width, 10),
    ).eval()


def _best_ms(fn: Any, args: tuple, repeats: int) -> float:
    """Best of `repeats` wall-clock times in milliseconds.

    The minimum is less sensitive than the mean to other work on a shared machine.
    """
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args)
        best = min(best, time.perf_counter() - start)
    return best * 1e3


def eager_vs_inductor(
    elements: int = 200_000, batch: int = 64, repeats: int = 30, mode: str = "default"
) -> dict[str, Any]:
    """Time a pointwise function and an MLP, eagerly and compiled with inductor.

    The first compiled call is timed separately: it includes tracing, code
    generation and the C++ compiler, and says nothing about steady-state speed.
    """
    device = pick_device()
    torch.manual_seed(0)
    x = torch.randn(elements, device=device)
    model = _mlp().to(device)
    xb = torch.randn(batch, 256, device=device)
    workloads = {"pointwise chain": (_numeric, (x,)), "MLP": (model, (xb,))}
    timings: dict[str, dict[str, float]] = {}
    compile_seconds: dict[str, float] = {}
    equal: dict[str, bool] = {}
    try:
        with torch.no_grad():
            for name, (fn, args) in workloads.items():
                fn(*args)  # warm-up, so one-time allocations are not timed
                eager_ms = _best_ms(fn, args, repeats)
                compiled = torch.compile(fn, mode=mode)
                start = time.perf_counter()
                out = compiled(*args)
                compile_seconds[name] = time.perf_counter() - start
                timings[name] = {"eager": eager_ms, "inductor": _best_ms(compiled, args, repeats)}
                equal[name] = torch.allclose(out, fn(*args), atol=1e-5)
    finally:
        torch.compiler.reset()
    return {
        "device": str(device),
        "mode": mode,
        "milliseconds per call (best of repeats)": timings,
        # Inductor caches generated kernels on disk, so a later run of this demo
        # reports a much shorter first call than the very first run.
        "seconds for the first compiled call": compile_seconds,
        "outputs equal eager": equal,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(eager_vs_inductor())
