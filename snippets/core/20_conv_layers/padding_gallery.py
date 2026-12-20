"""Padding layers and modes

From torch-tour core/20, Convolution, pooling and vision layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t20_conv_layers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def padding_gallery(pad: int = 2, value: float = 9.0) -> dict[str, Any]:
    """Every padding layer on a small tensor, in 1-D and 2-D, plus the 3-D shapes.

    The border rule changes what a convolution sees at the edge: zeros create an
    artificial edge, reflection and replication continue the image, circular
    padding is right for periodic data such as angles or wrapped maps.
    """
    line = torch.arange(1.0, 6.0).view(1, 1, 5)
    grid = torch.arange(1.0, 10.0).view(1, 1, 3, 3)
    cube = torch.arange(27.0).view(1, 1, 3, 3, 3)
    # Reflection needs pad < size (it mirrors without repeating the edge value),
    # circular needs pad <= size. Clamp instead of failing on a large slider value.
    p1, p2 = min(pad, 4), min(pad, 2)
    families = {
        "Zero": (nn.ZeroPad1d(p1), nn.ZeroPad2d(p2), nn.ZeroPad3d(p2)),
        "Constant": (
            nn.ConstantPad1d(p1, value),
            nn.ConstantPad2d(p2, value),
            nn.ConstantPad3d(p2, value),
        ),
        "Reflection": (nn.ReflectionPad1d(p1), nn.ReflectionPad2d(p2), nn.ReflectionPad3d(p2)),
        "Replication": (nn.ReplicationPad1d(p1), nn.ReplicationPad2d(p2), nn.ReplicationPad3d(p2)),
        "Circular": (nn.CircularPad1d(p1), nn.CircularPad2d(p2), nn.CircularPad3d(p2)),
    }
    one_d, two_d, shapes = {}, {}, []
    for family, (l1, l2, l3) in families.items():
        one_d[f"{family}Pad1d({p1})"] = l1(line)[0]
        two_d[f"{family}Pad2d({p2})"] = l2(grid)[0, 0]
        shapes.append(
            {
                "family": family,
                "1d: (1,1,5) ->": tuple(l1(line).shape),
                "2d: (1,1,3,3) ->": tuple(l2(grid).shape),
                "3d: (1,1,3,3,3) ->": tuple(l3(cube).shape),
            }
        )

    # F.pad is the general tool: one (left, right) pair per dimension, starting
    # from the LAST dimension, and the pairs may differ.
    asym = F.pad(grid, (2, 0, 0, 1), mode="constant", value=0.0)
    # Negative padding crops.
    cropped = F.pad(grid, (-1, -1, 0, 0))
    modes = {
        mode: bool(
            torch.equal(F.pad(grid, (p2,) * 4, mode=mode), two_d[f"{layer}Pad2d({p2})"][None, None])
        )
        for mode, layer in (
            ("reflect", "Reflection"),
            ("replicate", "Replication"),
            ("circular", "Circular"),
        )
    }
    # Convolutions can pad by themselves; padding_mode picks the same rules.
    conv_modes = {}
    for mode in ("zeros", "reflect", "replicate", "circular"):
        conv = nn.Conv1d(1, 1, 3, padding=1, padding_mode=mode, bias=False)
        with torch.no_grad():
            conv.weight.copy_(torch.tensor([[[1.0, 0.0, 0.0]]]))  # copies the left neighbour
        conv_modes[mode] = conv(line).flatten().tolist()
    return {
        "1d": one_d,
        "2d": two_d,
        "shapes": shapes,
        "F.pad(x, (2, 0, 0, 1)): left 2, bottom 1": asym[0, 0],
        "F.pad(x, (-1, -1, 0, 0)) crops to": tuple(cropped.shape),
        "F.pad mode equals the layer": modes,
        "Conv1d padding_mode: value seen left of each position": conv_modes,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(padding_gallery())
