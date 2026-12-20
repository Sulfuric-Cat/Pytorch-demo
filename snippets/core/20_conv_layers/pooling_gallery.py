"""Pooling layers on a small tensor

From torch-tour core/20, Convolution, pooling and vision layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t20_conv_layers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def pooling_gallery(
    kernel: int = 2, stride: int = 2, norm_type: float = 2.0, seed: int = 0
) -> dict[str, Any]:
    """All 2-D pooling layers on one 6x6 input, and the 1-D / 3-D / functional forms.

    Pooling shrinks the map and adds tolerance to small shifts. Adaptive pooling
    is defined by the output size instead of the window, which is how a network
    accepts images of any size before its final linear layer.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 10, (1, 1, 6, 6), generator=g).float()
    # FractionalMaxPool draws its window positions at random. Passing the
    # samples in makes the demo reproducible without seeding the global RNG.
    samples = torch.rand(1, 1, 2, generator=g)
    two_d = {
        "input": x[0, 0],
        f"MaxPool2d({kernel}, {stride})": nn.MaxPool2d(kernel, stride)(x)[0, 0],
        f"AvgPool2d({kernel}, {stride})": nn.AvgPool2d(kernel, stride)(x)[0, 0],
        # LPPool is (sum of x^p)^(1/p): p=1 is a sum, large p approaches max.
        f"LPPool2d(p={norm_type:g}, {kernel}, {stride})": nn.LPPool2d(norm_type, kernel, stride)(x)[
            0, 0
        ],
        "AdaptiveMaxPool2d(3)": nn.AdaptiveMaxPool2d(3)(x)[0, 0],
        "AdaptiveAvgPool2d(3)": nn.AdaptiveAvgPool2d(3)(x)[0, 0],
        # Global average pooling: the usual bridge from feature maps to a classifier.
        "AdaptiveAvgPool2d(1)": nn.AdaptiveAvgPool2d(1)(x)[0, 0],
        "FractionalMaxPool2d(2, output_size=4)": nn.FractionalMaxPool2d(
            2, output_size=4, _random_samples=samples
        )(x)[0, 0],
    }

    # Options that change the border handling.
    odd = torch.arange(25.0).view(1, 1, 5, 5)
    options = {
        "MaxPool2d(2) on 5x5 (floor)": tuple(nn.MaxPool2d(2)(odd).shape[2:]),
        # ceil_mode keeps the partial window at the border instead of dropping it.
        "MaxPool2d(2, ceil_mode=True) on 5x5": tuple(
            nn.MaxPool2d(2, ceil_mode=True)(odd).shape[2:]
        ),
        # With padding, the zeros are averaged in unless count_include_pad=False.
        "AvgPool2d(3, 1, padding=1) corner": float(
            nn.AvgPool2d(3, 1, padding=1)(odd + 1)[0, 0, 0, 0]
        ),
        "AvgPool2d(..., count_include_pad=False) corner": float(
            nn.AvgPool2d(3, 1, padding=1, count_include_pad=False)(odd + 1)[0, 0, 0, 0]
        ),
        "MaxPool2d(2, stride=1, dilation=2) on 5x5": tuple(
            nn.MaxPool2d(2, stride=1, dilation=2)(odd).shape[2:]
        ),
    }

    # (dims, layer class, functional form, arguments shared by both)
    pairs = [
        (1, nn.MaxPool1d, F.max_pool1d, (2,)),
        (1, nn.AvgPool1d, F.avg_pool1d, (2,)),
        (1, nn.LPPool1d, F.lp_pool1d, (2.0, 2)),
        (1, nn.AdaptiveMaxPool1d, F.adaptive_max_pool1d, (3,)),
        (1, nn.AdaptiveAvgPool1d, F.adaptive_avg_pool1d, (3,)),
        (2, nn.MaxPool2d, F.max_pool2d, (2,)),
        (2, nn.AvgPool2d, F.avg_pool2d, (2,)),
        (2, nn.LPPool2d, F.lp_pool2d, (2.0, 2)),
        (2, nn.AdaptiveMaxPool2d, F.adaptive_max_pool2d, (3,)),
        (2, nn.AdaptiveAvgPool2d, F.adaptive_avg_pool2d, (3,)),
        (3, nn.MaxPool3d, F.max_pool3d, (2,)),
        (3, nn.AvgPool3d, F.avg_pool3d, (2,)),
        (3, nn.LPPool3d, F.lp_pool3d, (2.0, 2)),
        (3, nn.AdaptiveMaxPool3d, F.adaptive_max_pool3d, (3,)),
        (3, nn.AdaptiveAvgPool3d, F.adaptive_avg_pool3d, (3,)),
    ]
    family = []
    inputs = {dims: torch.rand(1, 2, *([8] * dims), generator=g) for dims in (1, 2, 3)}
    for dims, cls, fn, args in pairs:
        t = inputs[dims]
        y = cls(*args)(t)
        family.append(
            {
                "layer": cls.__name__,
                "input": tuple(t.shape),
                "output": tuple(y.shape),
                "functional": f"F.{fn.__name__}",
                "functional == module": bool(torch.equal(fn(t, *args), y)),
            }
        )
    # Fractional pooling exists for 2-D and 3-D only.
    fractional = [
        (2, nn.FractionalMaxPool2d, F.fractional_max_pool2d),
        (3, nn.FractionalMaxPool3d, F.fractional_max_pool3d),
    ]
    for dims, cls, fn in fractional:
        t = inputs[dims]
        rs = torch.rand(1, 2, dims, generator=g)
        y = cls(2, output_size=5, _random_samples=rs)(t)
        family.append(
            {
                "layer": cls.__name__,
                "input": tuple(t.shape),
                "output": tuple(y.shape),
                "functional": f"F.{fn.__name__}",
                "functional == module": bool(
                    torch.equal(fn(t, 2, output_size=5, _random_samples=rs), y)
                ),
            }
        )
    return {"2d": two_d, "options": options, "family": family}


if __name__ == "__main__":
    from pprint import pprint

    pprint(pooling_gallery())
