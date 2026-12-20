"""Optical flow as colors

From torch-tour torchvision/08, Drawing and grid utilities. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t08_utils.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchvision.utils as utils


def _flows(size: int) -> dict[str, torch.Tensor]:
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
    return {
        "constant right": torch.stack([torch.ones_like(xs), torch.zeros_like(ys)]),
        "constant down-left": torch.stack([-torch.ones_like(xs), torch.ones_like(ys)]),
        "rotation": torch.stack([-ys, xs]),
        "zoom (expansion)": torch.stack([xs, ys]),
        "shear": torch.stack([ys, torch.zeros_like(xs)]),
    }


def flow_colors(size: int = 64, scale: float = 1.0) -> dict[str, Any]:
    """`flow_to_image` maps a (2, H, W) flow to an RGB image: hue is direction, saturation speed.

    The flow is divided by its own largest magnitude first, so the colors show
    relative speed only: a field and the same field times 10 look identical.
    """
    flows = {k: v * scale for k, v in _flows(size).items()}
    images = {k: utils.flow_to_image(v) for k, v in flows.items()}
    # A batch (N, 2, H, W) is accepted too; small fields keep the checks quick.
    small = {k: v[:, ::4, ::4] for k, v in flows.items()}
    batch = utils.flow_to_image(torch.stack(list(small.values())))
    rotation = small["rotation"]
    return {
        "images": images,
        "batched output shape": tuple(batch.shape),
        "scale invariant": bool(
            torch.equal(utils.flow_to_image(rotation), utils.flow_to_image(10 * rotation))
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(flow_colors())
