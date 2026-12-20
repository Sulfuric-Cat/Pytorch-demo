"""Networks: MLP, ConvNet, DuelingCnnDQNet, NoisyLinear

From torch-tour torchrl/03, Modules: actors, values, distributions, exploration. Runs on its own; needs torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t03_modules.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchrl.modules as rl_modules
from torch import nn


def _count(module: nn.Module) -> int:
    return sum(
        p.numel() for p in module.parameters() if not isinstance(p, nn.UninitializedParameter)
    )


def networks(width: int = 32, depth: int = 2, image: int = 32) -> list[dict[str, Any]]:
    """The building blocks, their output shapes and parameter counts.

    These are plain nn.Modules: they know nothing about TensorDicts until a
    TensorDictModule wraps them. Leaving `in_features` out makes MLP use lazy
    layers that size themselves on the first batch.
    """
    torch.manual_seed(0)
    x = torch.randn(8, 4)
    pixels = torch.randn(8, 3, image, image)
    built = {
        "MLP(in_features=4, out_features=2)": (
            rl_modules.MLP(in_features=4, out_features=2, num_cells=[width] * depth),
            x,
        ),
        "MLP(out_features=2) (lazy)": (
            rl_modules.MLP(out_features=2, depth=depth, num_cells=width),
            x,
        ),
        "ConvNet(num_cells=[16, 32])": (
            rl_modules.ConvNet(num_cells=[16, 32], kernel_sizes=3, strides=2),
            pixels,
        ),
        "DuelingCnnDQNet(out_features=4)": (
            rl_modules.DuelingCnnDQNet(
                out_features=4,
                cnn_kwargs={"num_cells": [16, 32], "kernel_sizes": 3, "strides": 2},
                mlp_kwargs={"num_cells": [width]},
            ),
            pixels,
        ),
        "NoisyLinear(4, 2)": (rl_modules.NoisyLinear(4, 2), x),
        "NoisyLazyLinear(2)": (rl_modules.NoisyLazyLinear(2), x),
    }
    rows = []
    for name, (module, inputs) in built.items():
        lazy_before = any(isinstance(p, nn.UninitializedParameter) for p in module.parameters())
        out = module(inputs)
        rows.append(
            {
                "module": name,
                "input": str(tuple(inputs.shape)),
                "output": str(tuple(out.shape)),
                "parameters": _count(module),
                "lazy until the first call": lazy_before,
                # ConvNet flattens its feature maps, so it can feed an MLP directly.
                "layers": ", ".join(type(m).__name__ for m in module.children())[:90] or "-",
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(networks())
