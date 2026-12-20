"""Feature pyramid and multi-scale RoI align

From torch-tour torchvision/07, Operators: NMS, RoI, boxes, losses and layers. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t07_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator
from typing import Any

import torch
import torchvision.ops as ops
import torchvision.ops.feature_pyramid_network as fpn_module


@contextlib.contextmanager
def seeded(seed: int) -> Iterator[None]:
    """Seed torch's global generator for a block, then restore it.

    v2 transforms draw their random parameters from the global generator and
    take no `generator` argument. `fork_rng` saves and restores its state, so a
    demo is reproducible without changing randomness for anything else.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        yield


def pyramid(seed: int = 0) -> dict[str, Any]:
    """Merge backbone stages top-down, then pool each box from the level that suits it.

    `FeaturePyramidNetwork` turns maps with different channel counts into maps
    with one channel count, adding upsampled coarse maps to finer ones.
    `MultiScaleRoIAlign` assigns a box to level floor(4 + log2(sqrt(area) / 224))
    (clamped to the available levels): small boxes read fine maps, large boxes
    coarse ones. Filling level l with the constant l reveals the choice.
    """
    with seeded(seed):
        stages = {
            "s4": torch.rand(1, 16, 32, 32),
            "s8": torch.rand(1, 32, 16, 16),
            "s16": torch.rand(1, 64, 8, 8),
        }
        fpn = ops.FeaturePyramidNetwork(
            [16, 32, 64], out_channels=24, extra_blocks=fpn_module.LastLevelMaxPool()
        )
        merged = fpn(stages)
    # Constant maps at strides 4 to 32 of a 128-pixel image. The pooler infers
    # each map's scale from its size relative to the image size passed below.
    levels = {
        name: torch.full((1, 1, 128 // s, 128 // s), float(i))
        for i, (name, s) in enumerate([("p2", 4), ("p3", 8), ("p4", 16), ("p5", 32)], 2)
    }
    pooler = ops.MultiScaleRoIAlign(
        list(levels), output_size=3, sampling_ratio=2, canonical_scale=56, canonical_level=4
    )
    sides = torch.tensor([6.0, 12.0, 20.0, 32.0, 48.0, 64.0, 90.0, 120.0])
    boxes = torch.stack([4 + 0 * sides, 4 + 0 * sides, 4 + sides, 4 + sides], dim=1)
    pooled = pooler(levels, [boxes], [(128, 128)])
    chosen = [int(v) for v in pooled.mean(dim=(1, 2, 3)).round().tolist()]
    expected = [min(5, max(2, math.floor(4 + math.log2(s / 56 + 1e-6)))) for s in sides.tolist()]
    return {
        "FPN input shapes": {k: tuple(v.shape) for k, v in stages.items()},
        "FPN output shapes": {k: tuple(v.shape) for k, v in merged.items()},
        "box sides": sides.tolist(),
        "level chosen": chosen,
        "formula floor(4 + log2(side / 56))": expected,
        "boxes": boxes,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(pyramid())
