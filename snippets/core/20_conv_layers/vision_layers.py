"""PixelShuffle, Upsample and ChannelShuffle

From torch-tour core/20, Convolution, pooling and vision layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t20_conv_layers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def vision_layers(factor: int = 2) -> dict[str, Any]:
    """The layers that rearrange or resample without learnable weights."""
    c = factor * factor
    # Channel k is filled with the value k, so the rearrangement is readable.
    x = torch.arange(float(c)).view(1, c, 1, 1).expand(1, c, 2, 2).contiguous()
    shuffled = nn.PixelShuffle(factor)(x)
    back = nn.PixelUnshuffle(factor)(shuffled)

    small = torch.tensor([[0.0, 1.0], [2.0, 3.0]]).view(1, 1, 2, 2)
    nearest = nn.UpsamplingNearest2d(scale_factor=factor)(small)
    bilinear = nn.UpsamplingBilinear2d(scale_factor=factor)(small)

    # Six channels in two groups of three: ChannelShuffle interleaves the groups,
    # which lets information cross between grouped convolutions (ShuffleNet).
    channels = torch.arange(6.0).view(1, 6, 1, 1)
    return {
        "input shape": tuple(x.shape),
        # (N, C*r*r, H, W) -> (N, C, H*r, W*r): depth becomes resolution.
        "PixelShuffle output shape": tuple(shuffled.shape),
        "PixelShuffle output (channel ids as values)": shuffled[0, 0],
        "PixelUnshuffle restores the input": bool(torch.equal(back, x)),
        "F.pixel_shuffle == layer": bool(torch.equal(F.pixel_shuffle(x, factor), shuffled)),
        "F.pixel_unshuffle == layer": bool(torch.equal(F.pixel_unshuffle(shuffled, factor), back)),
        "2x2 input": small[0, 0],
        "UpsamplingNearest2d": nearest[0, 0],
        "UpsamplingBilinear2d": bilinear[0, 0],
        # The two Upsampling*2d classes are thin wrappers that the docs call
        # deprecated in favor of interpolate; nn.Upsample is the general layer.
        "UpsamplingNearest2d == Upsample(mode='nearest')": bool(
            torch.equal(nearest, nn.Upsample(scale_factor=factor, mode="nearest")(small))
        ),
        # The wrapper fixes align_corners=True, which is NOT the default of
        # Upsample / interpolate: the corners keep their exact values.
        "UpsamplingBilinear2d == Upsample('bilinear', align_corners=True)": bool(
            torch.equal(
                bilinear,
                nn.Upsample(scale_factor=factor, mode="bilinear", align_corners=True)(small),
            )
        ),
        "... == Upsample('bilinear') with the default align_corners": bool(
            torch.equal(bilinear, nn.Upsample(scale_factor=factor, mode="bilinear")(small))
        ),
        "ChannelShuffle(2) on channels 0..5": nn.ChannelShuffle(2)(channels).flatten().tolist(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(vision_layers())
