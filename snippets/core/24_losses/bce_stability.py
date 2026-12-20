"""BCEWithLogitsLoss versus Sigmoid + BCELoss at large logits

From torch-tour core/24, Loss and distance functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t24_losses.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def bce_stability(limit: float = 30.0, steps: int = 61) -> dict[str, Any]:
    """The same loss, computed two ways in float32, for target 0.

    Sigmoid rounds to exactly 1.0 for logits above about 17 in float32, so
    log(1 - p) becomes log(0). BCELoss clamps the log at -100, giving a flat
    loss of 100 with zero gradient: the model is told it is very wrong but not
    in which direction. BCEWithLogitsLoss uses the log-sum-exp form and stays
    exact (loss = logit) with gradient 1.
    """
    logits = torch.linspace(-limit, limit, steps, requires_grad=True)
    # Target 0 is the side that breaks: large positive logits make 1 - p round to 0.
    target = torch.zeros(steps)
    fused = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    (grad_fused,) = torch.autograd.grad(fused.sum(), logits)
    split = F.binary_cross_entropy(torch.sigmoid(logits), target, reduction="none")
    (grad_split,) = torch.autograd.grad(split.sum(), logits)
    fused, split = fused.detach(), split.detach()
    saturated = torch.sigmoid(logits.detach()) == 1.0
    return {
        "x": logits.detach().tolist(),
        "loss": {
            "BCEWithLogitsLoss": fused.detach().tolist(),
            "Sigmoid + BCELoss": split.detach().tolist(),
        },
        "gradient": {
            "BCEWithLogitsLoss": grad_fused.tolist(),
            "Sigmoid + BCELoss": grad_split.tolist(),
        },
        "facts": {
            "smallest logit where float32 sigmoid == 1.0": float(logits.detach()[saturated].min())
            if saturated.any()
            else "none in range",
            "BCELoss value there (clamped log)": float(split[saturated][0])
            if saturated.any()
            else "-",
            "its gradient there": float(grad_split[saturated][0]) if saturated.any() else "-",
            "BCEWithLogitsLoss at the largest logit": round(float(fused[-1]), 4),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(bce_stability())
