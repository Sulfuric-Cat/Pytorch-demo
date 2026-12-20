"""Worked example: the straight-through estimator

From torch-tour core/15, Custom Function and gradient checking. Runs on its own; needs torch.

Generated from src/torch_tour/core/t15_custom_function.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.autograd import Function


def straight_through(levels: int = 4, steps: int = 60, lr: float = 0.2) -> dict[str, Any]:
    """Quantise in forward, pretend it was the identity in backward.

    Rounding has derivative zero almost everywhere, so nothing behind it can
    learn. The straight-through estimator (STE) passes the gradient through
    unchanged: biased, but it points the right way. This is how quantisation-
    aware training and hard discrete choices are trained.
    """

    class RoundSTE(Function):
        @staticmethod
        def forward(ctx, x, levels):
            return torch.round(x * levels) / levels

        @staticmethod
        def backward(ctx, grad_output):
            # The whole trick: d(round)/dx is replaced by 1.
            return grad_output, None

    def builtin(x: torch.Tensor, levels: int) -> torch.Tensor:
        return torch.round(x * levels) / levels

    x = torch.linspace(0, 1, 201, requires_grad=True)
    quantised = RoundSTE.apply(x, levels)
    (ste_grad,) = torch.autograd.grad(quantised.sum(), x)
    (true_grad,) = torch.autograd.grad(builtin(x, levels).sum(), x)

    # Learn a value through the quantiser: minimise (q(p) - target)².
    target = 0.8
    paths: dict[str, list[float]] = {}
    for name, quantiser in (("straight-through", RoundSTE.apply), ("torch.round", builtin)):
        p = torch.tensor(0.1, requires_grad=True)
        path = [p.item()]
        for _ in range(steps):
            loss = (quantiser(p, levels) - target) ** 2
            (grad,) = torch.autograd.grad(loss, p)
            with torch.no_grad():
                p -= lr * grad
            path.append(p.item())
        paths[name] = path
    return {
        "x": x.detach().tolist(),
        "curves": {
            "forward: round(x·L)/L": quantised.detach().tolist(),
            "backward with STE": ste_grad.tolist(),
            "backward of torch.round": true_grad.tolist(),
        },
        "paths": paths,
        "target": target,
        "final p with STE": paths["straight-through"][-1],
        "final p with torch.round": paths["torch.round"][-1],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(straight_through())
