"""Kernels per device: register_kernel, set_kernel_enabled, get_kernel

From torch-tour core/38, Custom operators and `__torch_function__`. Runs on its own; needs torch.

Generated from src/torch_tour/core/t38_custom_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import itertools
import os
from typing import Any

import torch
from torch import Tensor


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


# Operators live in one process-wide registry and cannot be redefined. Every
# demo run therefore uses a fresh namespace, so running a notebook cell twice
# defines new operators instead of failing with "already registered".
_RUN = itertools.count()


def _namespace(tag: str) -> str:
    return f"tour_{tag}_{os.getpid()}_{next(_RUN)}"


def _error(err: BaseException, width: int = 220) -> str:
    lines = [line for line in str(err).strip().splitlines() if line.strip()]
    first = lines[0] if lines else ""
    return f"{type(err).__name__}: {first[:width]}"


def kernels_per_device() -> dict[str, Any]:
    """Give an operator a CPU-specific kernel, switch it off, and fetch kernels directly."""
    ns = _namespace("kernels")
    device = pick_device()

    # Without device_types the body serves every device.
    @torch.library.custom_op(f"{ns}::scale", mutates_args=())
    def scale(x: Tensor) -> Tensor:
        return x * 2

    # A CPU kernel that takes precedence over the body on CPU. It multiplies by
    # 3 instead of 2 only so that the output shows which kernel ran.
    @scale.register_kernel("cpu")
    def _(x: Tensor) -> Tensor:
        return x * 3

    cpu = torch.ones(2)
    with_kernel = scale(cpu).tolist()
    # set_kernel_enabled switches a register_kernel kernel off temporarily; the
    # body takes over again.
    with scale.set_kernel_enabled("cpu", enabled=False):
        disabled = scale(cpu).tolist()
    after = scale(cpu).tolist()

    # device_types restricts the body itself to the listed devices.
    @torch.library.custom_op(f"{ns}::cpu_only", mutates_args=(), device_types="cpu")
    def cpu_only(x: Tensor) -> Tensor:
        return x * 2

    if device.type == "cpu":
        elsewhere = "only a CPU on this machine: nothing else to try"
    else:
        try:
            elsewhere = str(cpu_only(torch.ones(2, device=device)).tolist())
        except Exception as err:
            elsewhere = _error(err, 160)

    # get_kernel returns what the dispatcher would run for one key; calling it
    # skips every layer above that key (autograd, autocast, modes).
    kernel = torch.library.get_kernel("aten::add.Tensor", "CPU")
    keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.CPU)
    direct = kernel.call_boxed(keyset, torch.ones(2), torch.ones(2), alpha=3)
    return {
        "device": str(device),
        "body x * 2, cpu kernel x * 3: scale(ones) on cpu": with_kernel,
        "inside set_kernel_enabled('cpu', enabled=False)": disabled,
        "after the with-block": after,
        "scale on the picked device": scale(torch.ones(2, device=device)).tolist(),
        "device_types='cpu' op on another device": elsewhere,
        "get_kernel('aten::add.Tensor', 'CPU')": repr(kernel),
        "call_boxed(keyset, ones, ones, alpha=3)": direct.tolist(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(kernels_per_device())
