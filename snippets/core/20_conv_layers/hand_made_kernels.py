"""Hand-made kernels on an image

From torch-tour core/20, Convolution, pooling and vision layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t20_conv_layers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def test_image(size: int = 48) -> torch.Tensor:
    """A synthetic grayscale image (size, size) with edges in every direction.

    A bright square, a disc, a diagonal line and a smooth ramp: enough structure
    to tell an edge detector from a blur at a glance, with no dataset needed.
    """
    ys, xs = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    img = 0.25 * xs / (size - 1)
    q = size // 8
    img[q : 3 * q, q : 3 * q] = 1.0
    disc = (ys - 5.5 * q) ** 2 + (xs - 5.5 * q) ** 2 <= (1.6 * q) ** 2
    img[disc] = 0.8
    line = (ys - (size - 1 - xs)).abs() <= 0
    img[line] = 1.0
    return img.float()


KERNELS: dict[str, list[list[float]]] = {
    "identity": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
    "box blur": [[1 / 9] * 3] * 3,
    "gaussian blur": [[1 / 16, 2 / 16, 1 / 16], [2 / 16, 4 / 16, 2 / 16], [1 / 16, 2 / 16, 1 / 16]],
    "sharpen": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
    "sobel x (vertical edges)": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    "sobel y (horizontal edges)": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
    "laplacian (all edges)": [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
    "emboss": [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]],
}


def hand_made_kernels(size: int = 48, padding_mode: str = "replicate") -> dict[str, Any]:
    """Apply classic 3x3 filters with `F.conv2d`: what a convolution computes.

    A trained CNN learns kernels like these in its first layer. Writing them by
    hand shows that a convolution is nothing more than a weighted sum over a
    sliding window, with the same weights at every position.
    """
    img = test_image(size)
    x = img.view(1, 1, size, size)
    names = list(KERNELS)
    # conv2d wants weights shaped (out_channels, in_channels, kH, kW). Stacking
    # the kernels as 8 output channels applies all of them in one call.
    weight = torch.tensor([KERNELS[n] for n in names]).unsqueeze(1)
    # Pad by hand so the border mode is a choice. conv2d(padding=1) would pad
    # with zeros, which every edge filter then reports as an edge at the border.
    mode = "constant" if padding_mode == "zeros" else padding_mode
    padded = F.pad(x, (1, 1, 1, 1), mode=mode)
    out = F.conv2d(padded, weight)

    # The same computation through the layer class, to show the two are one thing.
    layer = nn.Conv2d(1, len(names), kernel_size=3, bias=False)
    with torch.no_grad():
        layer.weight.copy_(weight)
    return {
        "image": img,
        "kernels": {n: weight[i, 0] for i, n in enumerate(names)},
        "filtered": {n: out[0, i] for i, n in enumerate(names)},
        "output shape": tuple(out.shape),
        "nn.Conv2d with the same weights gives the same result": bool(
            torch.allclose(layer(padded), out)
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(hand_made_kernels())
