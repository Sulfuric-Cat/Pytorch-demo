"""Output-size explorer: kernel, stride, padding, dilation, groups

From torch-tour core/20, Convolution, pooling and vision layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t20_conv_layers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def _conv_out(size: int, kernel: int, stride: int, padding: int, dilation: int) -> int:
    # The formula from the Conv docs. The floor is what silently drops the last
    # rows or columns when the stride does not divide evenly.
    return (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


def _transposed_out(
    size: int, kernel: int, stride: int, padding: int, dilation: int, output_padding: int = 0
) -> int:
    return (size - 1) * stride - 2 * padding + dilation * (kernel - 1) + output_padding + 1


def conv_output_size(
    size: int = 12,
    kernel: int = 3,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
    channels: int = 4,
    transposed: bool = False,
) -> dict[str, Any]:
    """Compare the documented size formula with what the layer really returns.

    The coverage matrix shows which input positions feed each output position
    (found by pushing one-hot signals through a 1-D layer with all-one weights).
    It makes stride, dilation and the dropped border visible.
    """
    span = dilation * (kernel - 1) + 1
    if not transposed and span > size + 2 * padding:
        # Not a crash: the answer the layer itself would give, in plain words.
        return {"error": f"kernel span {span} is larger than the padded input {size + 2 * padding}"}
    if channels % groups:
        return {"error": f"groups={groups} must divide the channel count {channels}"}
    if transposed and padding > span - 1:
        return {"error": "padding removes more than the kernel adds: output would be empty"}

    make_out = _transposed_out if transposed else _conv_out
    predicted = make_out(size, kernel, stride, padding, dilation)
    classes = (
        (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)
        if transposed
        else (nn.Conv1d, nn.Conv2d, nn.Conv3d)
    )
    actual = {}
    for dims, cls in enumerate(classes, start=1):
        layer = cls(channels, channels, kernel, stride, padding, dilation=dilation, groups=groups)
        # The formula applies to every spatial dimension independently, so the
        # same numbers must come out for 1-D, 2-D and 3-D layers.
        x = torch.zeros(1, channels, *([size] * dims))
        actual[cls.__name__] = tuple(layer(x).shape[2:])

    # One-hot inputs: row i of the result tells which outputs input i reaches.
    ones = torch.ones(1, 1, kernel)
    eye = torch.eye(size).unsqueeze(1)
    if transposed:
        reach = F.conv_transpose1d(eye, ones, stride=stride, padding=padding, dilation=dilation)
    else:
        reach = F.conv1d(eye, ones, stride=stride, padding=padding, dilation=dilation)
    coverage = reach[:, 0].T  # (output position, input position)

    layer2d = classes[1](channels, channels, kernel, groups=groups)
    return {
        "formula": (
            "(in - 1)*stride - 2*padding + dilation*(kernel - 1) + output_padding + 1"
            if transposed
            else "floor((in + 2*padding - dilation*(kernel - 1) - 1) / stride) + 1"
        ),
        "predicted size per dimension": predicted,
        "actual": actual,
        "formula matches": all(set(shape) == {predicted} for shape in actual.values()),
        "kernel span with dilation": span,
        # Input positions that no output looks at (only possible when stride > 1
        # or the stride does not divide evenly).
        "input positions never used": int((coverage.sum(0) == 0).sum()),
        # Each group has its own filters that see only channels/groups inputs,
        # so the weight count drops by the factor `groups`.
        "weight shape (2d)": tuple(layer2d.weight.shape),
        "parameters (2d, with bias)": sum(p.numel() for p in layer2d.parameters()),
        "coverage": coverage,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(conv_output_size())
