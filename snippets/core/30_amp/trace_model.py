"""Tracing dtypes through a model

From torch-tour core/30, Automatic mixed precision. Runs on its own; needs torch.

Generated from src/torch_tour/core/t30_amp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def _generator(seed: int) -> torch.Generator:
    # A private Generator keeps the global RNG untouched, so calling a data
    # helper never changes the random numbers of the demo that called it.
    return torch.Generator().manual_seed(seed)


def shapes_images(
    n: int = 256, size: int = 16, noise: float = 0.1, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tiny grayscale images of three shapes (0 horizontal bar, 1 vertical bar, 2 square).

    Small enough for a CNN to learn in a second, and simple enough that the
    learned filters are recognisable as edge detectors.
    """
    g = _generator(seed)
    images = torch.zeros(n, 1, size, size)
    labels = torch.randint(0, 3, (n,), generator=g)
    for i, label in enumerate(labels.tolist()):
        r = int(torch.randint(2, size - 6, (1,), generator=g))
        c = int(torch.randint(2, size - 6, (1,), generator=g))
        if label == 0:
            images[i, 0, r : r + 2, 1 : size - 1] = 1.0
        elif label == 1:
            images[i, 0, 1 : size - 1, c : c + 2] = 1.0
        else:
            images[i, 0, r : r + 5, c : c + 5] = 1.0
    images += noise * torch.randn(images.shape, generator=g)
    return images.clamp(0, 1), labels


def _low_dtype(device: torch.device, dtype: str) -> torch.dtype:
    """The autocast dtype: the device's default, or the one asked for by name."""
    if dtype == "default":
        # float16 for CUDA, XPU and MPS, bfloat16 for CPU.
        return torch.get_autocast_dtype(device.type)
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


class InFloat32(nn.Module):
    """Run the wrapped module in float32 even inside an autocast region.

    The usual way to protect a numerically sensitive part of a model: switch
    autocast off locally and cast the incoming tensor up by hand.
    """

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, enabled=False):
            return self.module(x.float())


class _TraceNet(nn.Module):
    """A small image classifier with the usual layer types, each a module of its own."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.norm = nn.BatchNorm2d(8)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(8 * 8 * 8, 32)
        # Wrapped so that it runs in float32 whatever autocast says.
        self.layer_norm = InFloat32(nn.LayerNorm(32))
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(32, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.norm(self.conv(x))))
        return self.fc2(self.gelu(self.layer_norm(self.fc1(self.flatten(x)))))


def trace_model(dtype: str = "bfloat16", batch: int = 16) -> dict[str, Any]:
    """Run one forward and backward pass under CPU autocast and record every dtype.

    Forward hooks report each layer's output dtype. Unlisted layers (ReLU,
    pooling, BatchNorm on CPU) keep whatever dtype arrives, so once a
    convolution has produced bfloat16, much of the network stays in it. The
    LayerNorm is wrapped in `InFloat32`, a region with autocast switched off,
    so it and the GELU after it run in float32 until the next Linear casts
    down again. The parameters and their gradients stay float32: autocast
    casts copies.
    """
    low = _low_dtype(torch.device("cpu"), dtype)
    torch.manual_seed(0)
    model = _TraceNet()
    x, y = shapes_images(batch, seed=0)
    rows: list[dict[str, Any]] = []

    def record(name: str) -> Callable[[nn.Module, tuple, torch.Tensor], None]:
        def hook(module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
            rows.append(
                {
                    "layer": name,
                    "type": type(module).__name__,
                    "input dtype": _name(inputs[0].dtype),
                    "output dtype": _name(output.dtype),
                    "output bytes": output.numel() * output.element_size(),
                    "bytes in float32": output.numel() * 4,
                }
            )

        return hook

    handles = [m.register_forward_hook(record(n)) for n, m in model.named_children()]
    try:
        with torch.autocast("cpu", dtype=low):
            logits = model(x)
            # The loss belongs inside the region: cross_entropy is on the
            # float32 list and returns float32 from low-precision logits.
            loss = F.cross_entropy(logits, y)
    finally:
        for handle in handles:
            handle.remove()
    # backward() outside the region, as the docs recommend: each backward op
    # runs in the dtype its forward op used anyway.
    loss.backward()
    activation = sum(r["output bytes"] for r in rows)
    full = sum(r["bytes in float32"] for r in rows)
    return {
        "rows": rows,
        "loss dtype": _name(loss.dtype),
        "parameter dtypes": sorted({_name(p.dtype) for p in model.parameters()}),
        "gradient dtypes": sorted({_name(p.grad.dtype) for p in model.parameters()}),
        "activation bytes, float32": full,
        f"activation bytes, autocast {_name(low)}": activation,
        "ratio": activation / full,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(trace_model())
