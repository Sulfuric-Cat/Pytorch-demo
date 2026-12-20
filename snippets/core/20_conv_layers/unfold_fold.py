"""Unfold and Fold: convolution as patches times a matrix

From torch-tour core/20, Convolution, pooling and vision layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t20_conv_layers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def unfold_fold(size: int = 6, kernel: int = 3, stride: int = 1) -> dict[str, Any]:
    """`Unfold` cuts out sliding patches; `Fold` puts patches back by summing overlaps.

    A convolution is unfold + one matrix product, which is how custom
    patch-based operations (local attention, non-local means) are written.
    """
    g = torch.Generator().manual_seed(0)
    x = torch.arange(float(size * size)).view(1, 1, size, size)
    weight = torch.randn(2, 1, kernel, kernel, generator=g)

    patches = F.unfold(x, kernel_size=kernel, stride=stride)
    # Each column is one flattened patch: (N, C*k*k, number_of_patches).
    side = (size - kernel) // stride + 1
    by_matmul = (weight.view(2, -1) @ patches).view(1, 2, side, side)
    by_conv = F.conv2d(x, weight, stride=stride)

    # Fold is not the inverse of Unfold: overlapping positions are added up.
    # Folding all-one patches counts how often each pixel was covered, and
    # dividing by that count gives the true inverse.
    fold = nn.Fold(output_size=(size, size), kernel_size=kernel, stride=stride)
    refolded = fold(patches)
    counts = fold(torch.ones_like(patches))
    covered = counts > 0
    recovered = torch.where(covered, refolded / counts.clamp(min=1), x)
    return {
        "input": x[0, 0],
        "unfold output shape (N, C*k*k, L)": tuple(patches.shape),
        "first patch": patches[0, :, 0].view(kernel, kernel),
        "conv2d == weight @ unfold(x)": bool(torch.allclose(by_matmul, by_conv, atol=1e-4)),
        "nn.Unfold == F.unfold": bool(
            torch.equal(nn.Unfold(kernel_size=kernel, stride=stride)(x), patches)
        ),
        "nn.Fold == F.fold": bool(
            torch.equal(refolded, F.fold(patches, (size, size), kernel_size=kernel, stride=stride))
        ),
        "fold(unfold(x)) == x": bool(torch.equal(refolded, x)),
        "overlap count": counts[0, 0],
        # With stride > 1 some border pixels may belong to no patch at all;
        # those cannot be recovered and are left out of the comparison.
        "pixels in no patch": int((~covered).sum()),
        "fold(unfold(x)) / count == x (on covered pixels)": bool(torch.allclose(recovered, x)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(unfold_fold())
