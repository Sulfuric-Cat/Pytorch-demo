"""The meta device: shapes without data

From torch-tour core/01, Tensor creation, dtypes and devices. Runs on its own; needs torch.

Generated from src/torch_tour/core/t01_tensor_creation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def meta_shapes(batch: int = 8, channels: int = 3, size: int = 224) -> dict[str, Any]:
    """Run a model on tensors that have a shape and dtype but no storage.

    Useful to learn the output shape or parameter count of a huge model without
    allocating it, and it is how tools load checkpoints lazily.
    """
    model = torch.nn.Sequential(
        torch.nn.Conv2d(channels, 16, kernel_size=7, stride=2, padding=3),
        torch.nn.MaxPool2d(3, stride=2, padding=1),
        torch.nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(32, 10),
    ).to("meta")  # parameters lose their data, keep their shapes
    x = torch.empty(batch, channels, size, size, device="meta")
    shapes = {}
    out = x
    for layer in model:
        out = layer(out)  # only shape inference runs; no arithmetic happens
        shapes[type(layer).__name__ + f" #{len(shapes)}"] = tuple(out.shape)
    real_bytes = batch * channels * size * size * 4
    return {
        "input": tuple(x.shape),
        "layer outputs": shapes,
        "x.device": str(x.device),
        "bytes a real input would need": real_bytes,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(meta_shapes())
