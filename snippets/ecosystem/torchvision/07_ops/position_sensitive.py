"""Position-sensitive RoI pooling

From torch-tour torchvision/07, Operators: NMS, RoI, boxes, losses and layers. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t07_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchvision.ops as ops


def position_sensitive(output_size: int = 3) -> dict[str, Any]:
    """In `ps_roi_align`/`ps_roi_pool` each output bin reads its own channel group.

    The input needs C_out * k * k channels for a k x k output. Bin (i, j) is
    pooled only from channel group i*k + j, so the network can learn separate
    "top-left part", "centre part" ... detectors (R-FCN). Filling channel c
    with the constant c makes the routing visible: bin (i, j) reads i*k + j.
    """
    k = output_size
    # expand() makes a view without copying: k*k constant channels of 32 x 32.
    features = (
        torch.arange(k * k, dtype=torch.float32).view(1, k * k, 1, 1).expand(1, k * k, 32, 32)
    )
    box = torch.tensor([[0.0, 4.0, 4.0, 28.0, 28.0]])
    align = ops.ps_roi_align(features, box, k, sampling_ratio=2)
    pool = ops.ps_roi_pool(features, box, k)
    return {
        "input channels": k * k,
        "output shape": tuple(align.shape),
        "ps_roi_align bins": align[0, 0],
        "ps_roi_pool bins": pool[0, 0],
        "PSRoIAlign module equals": bool(
            torch.equal(ops.PSRoIAlign(k, 1.0, 2)(features, box), align)
        ),
        "PSRoIPool module equals": bool(torch.equal(ops.PSRoIPool(k, 1.0)(features, box), pool)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(position_sensitive())
