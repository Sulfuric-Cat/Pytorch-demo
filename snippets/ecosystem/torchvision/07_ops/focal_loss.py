"""Focal loss

From torch-tour torchvision/07, Operators: NMS, RoI, boxes, losses and layers. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t07_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as nnf
import torchvision.ops as ops


def focal_loss(gamma: float = 2.0, alpha: float = 0.25) -> dict[str, Any]:
    """`sigmoid_focal_loss` down-weights examples the model already gets right.

    In dense detection almost every anchor is easy background. Cross-entropy
    still spends most of its total on them; the factor (1 - p_t)^gamma shrinks
    their loss towards zero, and alpha balances the positive class.
    """
    p = torch.linspace(0.01, 0.99, 99)
    logits = torch.log(p / (1 - p))
    ones = torch.ones_like(p)
    curves = {"cross-entropy": nnf.binary_cross_entropy_with_logits(logits, ones, reduction="none")}
    for g in sorted({0.0, 1.0, gamma, 5.0}):
        curves[f"focal, gamma={g:g}"] = ops.sigmoid_focal_loss(logits, ones, alpha=alpha, gamma=g)
    # How much smaller the loss of a well-classified positive (p = 0.9) becomes.
    i = 89
    return {
        "p (probability of the true class)": p,
        "curves": curves,
        "loss ratio focal/CE at p=0.9": float(
            curves[f"focal, gamma={gamma:g}"][i] / curves["cross-entropy"][i]
        ),
        "focal with gamma=0 equals alpha * CE": bool(
            torch.allclose(curves["focal, gamma=0"], alpha * curves["cross-entropy"], atol=1e-6)
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(focal_loss())
