"""CUDA graphs: marking where a step begins

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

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


def cudagraph_steps(steps: int = 3) -> dict[str, Any]:
    """mode="reduce-overhead" replays CUDA graphs; outputs of one step are freed by the next.

    The compiler assumes each call of a compiled function starts a new step.
    When one step calls compiled code more than once, that guess is wrong and
    `cudagraph_mark_step_begin` states the boundary explicitly.
    """

    @torch.compile(mode="reduce-overhead")
    def noise() -> torch.Tensor:
        return torch.rand(4, device=pick_device())

    sums = []
    try:
        for _ in range(steps):
            torch.compiler.cudagraph_mark_step_begin()
            # Both results belong to the same step, so both are still alive here.
            sums.append((noise() + noise()).sum().item())
    finally:
        torch.compiler.reset()
    return {"steps": steps, "sum per step": sums}


if __name__ == "__main__":
    from pprint import pprint

    pprint(cudagraph_steps())
