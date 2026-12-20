"""The channels_last memory format

From torch-tour core/29, CNN training: filters and feature maps. Runs on its own; needs torch.

Generated from src/torch_tour/core/t29_cnn.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from typing import Any

import torch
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


def channels_last(batch: int = 16, size: int = 64, repeats: int = 3) -> dict[str, Any]:
    """Store images as N-H-W-C in memory while the shape stays N-C-H-W.

    Only the order of the numbers in memory changes (the strides), not the
    shape and not the results. Convolution kernels on many backends (cuDNN with
    mixed precision, oneDNN on CPU) are faster in this layout. Whether it pays
    off depends on hardware and model, so the timing is reported, not promised.
    """
    g = torch.Generator().manual_seed(0)
    device = pick_device()
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU()
    ).to(device)
    x = torch.randn(batch, 3, size, size, generator=g).to(device)

    def timed(module: nn.Module, inputs: torch.Tensor) -> tuple[torch.Tensor, float]:
        with torch.no_grad():
            module(inputs)  # warm-up: the first call pays one-time setup costs
            start = time.perf_counter()
            for _ in range(repeats):
                out = module(inputs)
            if device.type != "cpu":
                torch.accelerator.synchronize()
        return out, (time.perf_counter() - start) / repeats

    reference, seconds_nchw = timed(model, x)

    # Module.to(memory_format=...) converts the 4-D weights; the input is
    # converted separately. A conv chooses its output layout from both: here
    # on CPU either one being channels_last already gives channels_last
    # output, but converting both is the documented recipe and keeps every
    # layer in one layout, without conversions in between.
    model_cl = model.to(memory_format=torch.channels_last)
    x_cl = x.to(memory_format=torch.channels_last)
    out_cl, seconds_nhwc = timed(model_cl, x_cl)
    return {
        "shape, contiguous (NCHW)": tuple(x.shape),
        "shape, channels_last": tuple(x_cl.shape),
        "strides, contiguous (NCHW)": x.stride(),
        "strides, channels_last": x_cl.stride(),
        "x_cl.is_contiguous()": x_cl.is_contiguous(),
        "x_cl.is_contiguous(memory_format=torch.channels_last)": x_cl.is_contiguous(
            memory_format=torch.channels_last
        ),
        "same values at the same index": bool(torch.equal(x, x_cl)),
        "conv weight is channels_last": model_cl[0].weight.is_contiguous(
            memory_format=torch.channels_last
        ),
        "output stays channels_last": out_cl.is_contiguous(memory_format=torch.channels_last),
        "outputs equal (allclose)": bool(torch.allclose(reference, out_cl, atol=1e-5)),
        "max |difference|": float((reference - out_cl).abs().max()),
        # .contiguous() goes back to the default layout.
        "x_cl.contiguous().stride()": x_cl.contiguous().stride(),
        "seconds per forward, NCHW (reported only)": seconds_nchw,
        "seconds per forward, channels_last (reported only)": seconds_nhwc,
        "device": str(device),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(channels_last())
