"""Default gradient layouts

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def gradient_layout() -> dict[str, Any]:
    """The memory layout of `.grad` follows the parameter, unless told otherwise.

    Optimizers run `param -= lr * grad` elementwise, which is fastest when both
    tensors walk memory in the same order. The engine therefore gives the first
    gradient of a leaf the strides of the leaf, copying if it has to.
    """
    g = torch.Generator().manual_seed(0)
    # A permuted leaf: its strides are not the row-major ones for its shape.
    p = torch.randn(2, 3, 4, generator=g).permute(2, 0, 1).requires_grad_()
    other = torch.randn(4, 2, 3, generator=g)

    (p * other).sum().backward()
    enforced = p.grad.stride()
    p.grad = None
    # The gradient arriving at p is a freshly computed tensor with ordinary
    # row-major strides. With enforcement off the engine may keep it as it is
    # instead of copying it into p's layout.
    with torch.autograd.grad_mode.enforce_grad_layout_policy(False):
        (p * other).sum().backward()
    relaxed = p.grad.stride()
    return {
        "p.shape": tuple(p.shape),
        "p.stride()": p.stride(),
        "p.is_contiguous()": p.is_contiguous(),
        "p.grad.stride() by default": enforced,
        "p.grad.stride() under enforce_grad_layout_policy(False)": relaxed,
        "the values are the same either way": bool(torch.equal(p.grad, other)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(gradient_layout())
