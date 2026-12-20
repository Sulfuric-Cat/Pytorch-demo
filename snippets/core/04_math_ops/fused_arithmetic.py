"""Fused and weighted arithmetic

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def fused_arithmetic(weight: float = 0.25) -> dict[str, Any]:
    """Functions that combine three tensors in one call: addcmul, addcdiv, lerp, softmax.

    Optimizers are written with these: one pass over memory, no temporaries.
    """
    t = torch.tensor([1.0, 2.0, 3.0])
    a = torch.tensor([2.0, 4.0, 6.0])
    b = torch.tensor([4.0, 4.0, 4.0])
    logits = torch.tensor([1.0, 2.0, 3.0])
    return {
        # t + value * a * b
        "addcmul(t, a, b, value=0.5)": torch.addcmul(t, a, b, value=0.5),
        # t + value * a / b: the shape of Adam's update, param - lr * m / sqrt(v).
        "addcdiv(t, a, b, value=0.5)": torch.addcdiv(t, a, b, value=0.5),
        # lerp(start, end, w) = start + w * (end - start): the exponential
        # moving average used for target networks and weight averaging.
        f"lerp(t, a, {weight})": torch.lerp(t, a, weight),
        "t + w * (a - t)": t + weight * (a - t),
        # clamp accepts tensors as bounds, one bound per element.
        "clamp(a, min=t, max=b)": torch.clamp(a, min=t, max=b),
        # softmax is listed with the pointwise ops but couples the elements of a
        # dimension: exponentiate, then divide by the sum.
        "softmax(logits, dim=0)": torch.softmax(logits, dim=0),
        "softmax sums to": torch.softmax(logits, dim=0).sum().item(),
        # add and sub take a scale for the second operand: t + alpha * a.
        "add(t, a, alpha=10)": torch.add(t, a, alpha=10),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(fused_arithmetic())
