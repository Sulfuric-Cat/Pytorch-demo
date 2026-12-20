"""Worked example: an op that clips the gradient passing through it

From torch-tour core/15, Custom Function and gradient checking. Runs on its own; needs torch.

Generated from src/torch_tour/core/t15_custom_function.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.autograd import Function


def clipped_gradient(limit: float = 1.0) -> dict[str, Any]:
    """Identity in forward, clamp in backward.

    Placed in front of a layer it bounds the gradient that layer receives, per
    element and at one chosen place in the network, unlike
    `clip_grad_norm_`, which rescales all parameter gradients at once.
    """

    class ClipGrad(Function):
        @staticmethod
        def forward(ctx, x, limit):
            ctx.limit = limit
            # A fresh view makes the output a tensor of its own. Returning
            # the input object itself is the convention for in-place Functions
            # (see mark_dirty below).
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output.clamp(-ctx.limit, ctx.limit), None

    x = torch.linspace(-3, 3, 121, requires_grad=True)
    # d/dx of x²/2 is x, so the gradient arriving at the op is x itself.
    (plain,) = torch.autograd.grad((x**2 / 2).sum(), x)
    (clipped,) = torch.autograd.grad((ClipGrad.apply(x, limit) ** 2 / 2).sum(), x)
    return {
        "x": x.detach().tolist(),
        "curves": {
            "gradient without the op": plain.tolist(),
            f"with ClipGrad(limit={limit})": clipped.tolist(),
        },
        "forward is the identity": bool(torch.equal(ClipGrad.apply(x, limit), x)),
        "largest |gradient| after clipping": float(clipped.abs().max()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(clipped_gradient())
