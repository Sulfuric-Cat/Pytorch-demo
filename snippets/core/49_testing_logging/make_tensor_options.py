"""make_tensor: test inputs with the awkward cases built in

From torch-tour core/49, Testing, monitoring and logging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t49_testing_logging.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch._logging
import torch.monitor
from torch.testing import make_tensor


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


def _outcome(check: Any) -> str:
    """Run one assert_close call and describe what happened in one string."""
    try:
        check()
        return "passes"
    except (AssertionError, TypeError, ValueError) as err:
        return f"{type(err).__name__}: {str(err).strip()}"


def make_tensor_options(
    dtype: str = "float32", low: float | None = None, high: float | None = None
) -> dict[str, Any]:
    """Random tensors for tests, with switches for the cases that break code.

    Unlike torch.rand, make_tensor picks a sensible range per dtype, can make
    the result non-contiguous, can avoid zeros (for division tests), and
    clamps limits to what the dtype can represent.
    """
    device = pick_device()
    torch_dtype = getattr(torch, dtype)
    # make_tensor takes no generator; seeding the global RNG is the only way to
    # make it repeatable.
    torch.manual_seed(0)
    sample = make_tensor(1000, dtype=torch_dtype, device=device, low=low, high=high)
    out: dict[str, Any] = {
        "device": str(device),
        # For complex dtypes the real and imaginary parts each get the range.
        "min": (sample.real if sample.is_complex() else sample).min().item(),
        "max": (sample.real if sample.is_complex() else sample).max().item(),
        "first values": sample[:6].tolist(),
    }
    # noncontiguous=True: same values, but laid out with gaps in memory, so
    # code that silently assumes contiguity fails in the test, not in production.
    strided = make_tensor(3, 4, dtype=torch_dtype, device=device, noncontiguous=True)
    out["noncontiguous: is_contiguous()"] = strided.is_contiguous()
    out["noncontiguous: stride()"] = strided.stride()
    channels_last = make_tensor(
        2, 3, 4, 4, dtype=torch_dtype, device=device, memory_format=torch.channels_last
    )
    out["memory_format=channels_last: stride()"] = channels_last.stride()
    no_zero = make_tensor(1000, dtype=torch_dtype, device=device, low=0, high=2, exclude_zero=True)
    out["exclude_zero: zeros left"] = int((no_zero == 0).sum())
    if torch_dtype != torch.bool:
        # Zeros are replaced with 1 for integers and with finfo.tiny for floats.
        out["exclude_zero: smallest |value|"] = no_zero.abs().min().item()
    if torch_dtype.is_floating_point or torch_dtype.is_complex:
        grad = make_tensor(3, dtype=torch_dtype, device=device, requires_grad=True)
        out["requires_grad=True: is a leaf"] = grad.is_leaf and grad.requires_grad
    else:
        out["requires_grad=True"] = _outcome(
            lambda: make_tensor(3, dtype=torch_dtype, device=device, requires_grad=True)
        )
    out["noncontiguous and memory_format together"] = _outcome(
        lambda: make_tensor(
            2,
            3,
            4,
            4,
            dtype=torch_dtype,
            device=device,
            noncontiguous=True,
            memory_format=torch.channels_last,
        )
    )
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(make_tensor_options())
