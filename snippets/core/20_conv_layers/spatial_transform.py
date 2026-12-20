"""A spatial transform with affine_grid and grid_sample

From torch-tour core/20, Convolution, pooling and vision layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t20_conv_layers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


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


def spatial_transform(
    angle: float = 30.0,
    zoom: float = 1.0,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    size: int = 48,
) -> dict[str, Any]:
    """Rotate, zoom and shift an image by resampling it on a transformed grid.

    `affine_grid` turns a 2x3 matrix into, for every OUTPUT pixel, the input
    coordinate to read from (in [-1, 1] units); `grid_sample` does the reading.
    Because the matrix maps output to input, it is the inverse of the motion you
    see. Everything is differentiable, which is what a spatial transformer
    network trains through.
    """
    img = test_image(size).view(1, 1, size, size)
    a = math.radians(angle)
    # Output -> input mapping: dividing by `zoom` makes the content look larger.
    theta = torch.tensor(
        [
            [math.cos(a) / zoom, -math.sin(a) / zoom, shift_x],
            [math.sin(a) / zoom, math.cos(a) / zoom, shift_y],
        ]
    ).unsqueeze(0)
    grid = F.affine_grid(theta, list(img.shape), align_corners=False)
    warped = F.grid_sample(img, grid, mode=mode, padding_mode=padding_mode, align_corners=False)

    identity = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    same = F.grid_sample(
        img, F.affine_grid(identity, list(img.shape), align_corners=False), align_corners=False
    )
    theta_grad = theta.clone().requires_grad_()
    F.grid_sample(
        img, F.affine_grid(theta_grad, list(img.shape), align_corners=False), align_corners=False
    ).sum().backward()
    return {
        "input": img[0, 0],
        "warped": warped[0, 0],
        "theta": theta[0],
        # (N, H_out, W_out, 2): an (x, y) pair per output pixel, x first.
        "grid shape": tuple(grid.shape),
        "grid corner (top-left) reads input (x, y)": grid[0, 0, 0].tolist(),
        "identity theta reproduces the image": bool(torch.allclose(same, img, atol=1e-5)),
        "gradient reaches theta": bool(theta_grad.grad.abs().sum() > 0),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(spatial_transform())
