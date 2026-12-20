"""Receptive field growth through stacked layers

From torch-tour core/20, Convolution, pooling and vision layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t20_conv_layers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def receptive_field(
    layers: int = 4, kernel: int = 3, stride: int = 1, dilation: int = 1, size: int = 65
) -> dict[str, Any]:
    """How much of the input one output unit can see, measured with autograd.

    The gradient of a single output unit with respect to the input is non-zero
    exactly inside its receptive field. Its magnitude is far from uniform: the
    centre is counted on many more paths than the rim, so the *effective*
    receptive field is much smaller than the theoretical one.
    """
    convs = []
    for _ in range(layers):
        conv = nn.Conv2d(1, 1, kernel, stride=stride, dilation=dilation, bias=False)
        # All-one weights: the gradient then counts paths from input to output.
        nn.init.ones_(conv.weight)
        convs.append(conv)
    net = nn.Sequential(*convs)

    # The closed form: each layer adds (k-1)*dilation steps, measured in input
    # pixels, i.e. multiplied by the product of all earlier strides.
    field, jump, growth = 1, 1, []
    for _ in range(layers):
        field += (kernel - 1) * dilation * jump
        jump *= stride
        growth.append(field)

    if field > size:
        # The measurement needs the whole field to fit inside the input.
        return {
            "receptive field after each layer (formula)": growth,
            "error": f"the field ({field} px) is larger than the {size} px input",
        }
    x = torch.zeros(1, 1, size, size, requires_grad=True)
    out = net(x)
    centre = out[0, 0, out.shape[2] // 2, out.shape[3] // 2]
    (grad,) = torch.autograd.grad(centre, x)
    touched = grad[0, 0] > 0
    # Extent from the first to the last touched row. With stride > kernel there
    # are untouched rows in between: the field has holes, its extent does not change.
    hit = touched.any(dim=1).nonzero().flatten()
    rows = int(hit[-1] - hit[0]) + 1
    weights = grad[0, 0] / grad.max()
    return {
        "receptive field after each layer (formula)": growth,
        "theoretical size": field,
        "measured extent (non-zero gradient)": rows,
        "formula matches measurement": rows == field,
        # Share of the field whose weight is at least half of the centre's.
        "pixels with at least half the peak weight": int((weights >= 0.5).sum()),
        "pixels in the field": int(touched.sum()),
        "output size": tuple(out.shape[2:]),
        "influence": weights,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(receptive_field())
