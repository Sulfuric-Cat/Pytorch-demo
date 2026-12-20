"""Transposed convolution and checkerboard artifacts

From torch-tour core/20, Convolution, pooling and vision layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t20_conv_layers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def transposed_checkerboard(kernel: int = 3, stride: int = 2, size: int = 6) -> dict[str, Any]:
    """Why upsampling with ConvTranspose2d can print a grid onto the output.

    A transposed convolution stamps the kernel once per input pixel, `stride`
    apart. When the kernel size is not a multiple of the stride, the stamps
    overlap unevenly: some output pixels receive more contributions than their
    neighbours. With a constant input and constant weights that unevenness is
    the whole output. Resize-then-convolve has no such pattern.
    """
    x = torch.ones(1, 1, size, size)
    up = nn.ConvTranspose2d(1, 1, kernel, stride=stride, bias=False)
    nn.init.ones_(up.weight)
    stamped = up(x)[0, 0].detach()
    # The outermost kernel-1 pixels always get fewer stamps (there is nothing
    # beyond the border to overlap with), so uniformity is judged on the interior.
    edge = kernel - 1
    inner = stamped[edge : stamped.shape[0] - edge, edge : stamped.shape[1] - edge]
    # The alternative: nearest-neighbour upsampling, then an ordinary convolution.
    # Zero padding is added by hand (left and right may differ for even kernels)
    # so that the output keeps the upsampled size.
    conv = nn.Conv2d(1, 1, kernel, bias=False)
    nn.init.ones_(conv.weight)
    before, after = (kernel - 1) // 2, kernel // 2
    upsampled = F.interpolate(x, scale_factor=stride, mode="nearest")
    resized = conv(F.pad(upsampled, (before, after, before, after)))[0, 0].detach()
    inner_resized = resized[after : resized.shape[0] - after, after : resized.shape[1] - after]
    return {
        "ConvTranspose2d: contributions per output pixel": stamped,
        "upsample + Conv2d": resized,
        "transposed output size": tuple(stamped.shape),
        "kernel divisible by stride": kernel % stride == 0,
        "interior is uniform (transposed)": bool(inner.min() == inner.max()),
        "interior min / max (transposed)": (float(inner.min()), float(inner.max())),
        "interior is uniform (upsample + conv)": bool(inner_resized.min() == inner_resized.max()),
        # Several input sizes of a strided convolution map to the same output
        # size. output_padding (always smaller than the stride) says which one
        # to invert by adding rows on one side.
        "with output_padding=stride-1": tuple(
            nn.ConvTranspose2d(1, 1, kernel, stride=stride, output_padding=stride - 1)(x).shape[2:]
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(transposed_checkerboard())
