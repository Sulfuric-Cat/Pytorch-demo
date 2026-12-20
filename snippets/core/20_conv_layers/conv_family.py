"""Convolution classes, lazy variants and functional forms

From torch-tour core/20, Convolution, pooling and vision layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t20_conv_layers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def conv_family(size: int = 8, channels: int = 3) -> list[dict[str, Any]]:
    """Every convolution layer once, checked against its `nn.functional` twin.

    The classes own the weights; the functions take them as arguments. The lazy
    variants infer `in_channels` from the first input (see core/19).
    """
    torch.manual_seed(0)
    family = [
        (1, nn.Conv1d, nn.LazyConv1d, F.conv1d),
        (1, nn.ConvTranspose1d, nn.LazyConvTranspose1d, F.conv_transpose1d),
        (2, nn.Conv2d, nn.LazyConv2d, F.conv2d),
        (2, nn.ConvTranspose2d, nn.LazyConvTranspose2d, F.conv_transpose2d),
        (3, nn.Conv3d, nn.LazyConv3d, F.conv3d),
        (3, nn.ConvTranspose3d, nn.LazyConvTranspose3d, F.conv_transpose3d),
    ]
    rows = []
    for dims, cls, lazy_cls, fn in family:
        x = torch.randn(2, channels, *([size] * dims))
        layer = cls(channels, 4, kernel_size=3, stride=2, padding=1)
        lazy = lazy_cls(4, kernel_size=3, stride=2, padding=1)
        lazy(x)
        y = layer(x)
        rows.append(
            {
                "layer": cls.__name__,
                "input": tuple(x.shape),
                "output": tuple(y.shape),
                # Transposed layers store (in, out, ...): the two channel axes
                # are swapped relative to a normal convolution.
                "weight": tuple(layer.weight.shape),
                "lazy class": lazy_cls.__name__,
                "lazy layer became": type(lazy).__name__,
                "functional form": f"F.{fn.__name__}",
                "functional == module": bool(
                    torch.allclose(
                        fn(x, layer.weight, layer.bias, stride=2, padding=1), y, atol=1e-6
                    )
                ),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(conv_family())
