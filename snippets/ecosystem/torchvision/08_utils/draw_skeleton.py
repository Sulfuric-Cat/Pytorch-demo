"""Keypoints and a skeleton

From torch-tour torchvision/08, Drawing and grid utilities. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t08_utils.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import torch
import torchvision.utils as utils

# A stick figure: head, neck, hands, hips, feet (x, y in a 128-pixel image).
_FIGURE = [[64, 20], [64, 38], [40, 60], [88, 60], [64, 74], [48, 110], [80, 110]]


_BONES = [(0, 1), (1, 2), (1, 3), (1, 4), (4, 5), (4, 6)]


def draw_skeleton(radius: int = 4, width: int = 3, hide_right_hand: bool = False) -> dict:
    """`draw_keypoints` draws points (instances, K, 2) and optional connections.

    `connectivity` lists pairs of keypoint indices to join. `visibility`
    (instances, K) hides points a dataset marks as not visible, together with
    every connection that touches them, instead of drawing them at (0, 0).
    `colors` applies to the points only: the connections are drawn with PIL's
    default line color (white in torchvision 0.29), hence the dark background.
    """
    image = torch.full((3, 128, 128), 40, dtype=torch.uint8)
    points = torch.tensor([_FIGURE], dtype=torch.float32)
    visibility = torch.ones(1, len(_FIGURE), dtype=torch.bool)
    if hide_right_hand:
        visibility[0, 3] = False
    drawn = utils.draw_keypoints(
        image,
        points,
        connectivity=_BONES,
        colors="#E69F00",
        radius=radius,
        width=width,
        visibility=visibility,
    )
    return {"drawn": drawn, "keypoints": len(_FIGURE), "connections": _BONES}


if __name__ == "__main__":
    from pprint import pprint

    pprint(draw_skeleton())
