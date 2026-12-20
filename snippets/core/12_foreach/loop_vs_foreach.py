"""Python loop versus foreach: timing over many small tensors

From torch-tour core/12, Foreach operations. Runs on its own; needs torch.

Generated from src/torch_tour/core/t12_foreach.py by tools/snippets.py. Edit that file, not this one.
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


FE = torch.foreach


def loop_vs_foreach(
    tensor_size: int = 16, repeats: int = 200, device: str = "auto"
) -> list[dict[str, Any]]:
    """Time `x += 0.1 * y` over a list of tensors, as a loop and as one foreach call.

    The work per tensor is tiny, so the loop's cost is almost all per-call
    overhead. Timings on a shared machine are noisy and only reported.
    """
    target = pick_device(device)

    def sync() -> None:
        # Accelerator calls are asynchronous: wait before reading the clock.
        if target.type != "cpu":
            torch.accelerator.synchronize()

    rows = []
    for count in (10, 100, 1000):
        g = torch.Generator().manual_seed(count)
        xs = [torch.randn(tensor_size, generator=g).to(target) for _ in range(count)]
        ys = [torch.randn(tensor_size, generator=g).to(target) for _ in range(count)]

        def loop(xs=xs, ys=ys) -> None:
            for a, b in zip(xs, ys, strict=True):
                a.add_(b, alpha=0.1)

        def foreach(xs=xs, ys=ys) -> None:
            FE.add_(xs, ys, alpha=0.1)

        timings = {}
        for name, fn in (("loop", loop), ("foreach", foreach)):
            fn()  # warm-up
            sync()
            # Fewer repeats for long lists keeps the demo well under a second.
            reps = max(2, repeats * 100 // count)
            start = time.perf_counter()
            for _ in range(reps):
                fn()
            sync()
            timings[name] = (time.perf_counter() - start) / reps * 1e6
        rows.append(
            {
                "tensors": count,
                "device": str(target),
                "loop (µs per step)": round(timings["loop"], 1),
                "foreach (µs per step)": round(timings["foreach"], 1),
                "loop / foreach": round(timings["loop"] / timings["foreach"], 2),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(loop_vs_foreach())
