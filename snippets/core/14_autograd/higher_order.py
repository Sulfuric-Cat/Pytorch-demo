"""Higher-order gradients

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def higher_order(order: int = 3, points: int = 81, span: float = 3.0) -> dict[str, Any]:
    """Differentiate tanh repeatedly by differentiating the gradient's own graph.

    `create_graph=True` records the backward pass itself, so its result can be
    differentiated again. Without it the gradient is a plain tensor with no
    history.
    """
    x = torch.linspace(-span, span, points, dtype=torch.float64, requires_grad=True)
    y = torch.tanh(x)
    curves = {"tanh(x)": y.detach().tolist()}
    current = y
    for k in range(1, order + 1):
        # Each y_i depends only on x_i, so the gradient of the sum is the
        # elementwise derivative. The last pass does not need a graph.
        (current,) = torch.autograd.grad(current.sum(), x, create_graph=k < order)
        curves[f"derivative {k}"] = current.detach().tolist()

    t = torch.tanh(x.detach())
    plain = torch.autograd.grad(torch.tanh(x).sum(), x)[0]
    return {
        "x": x.detach().tolist(),
        "curves": curves,
        "max error of derivative 1 against 1 - tanh²": float(
            (torch.tensor(curves["derivative 1"]) - (1 - t**2)).abs().max()
        ),
        "last gradient has a grad_fn": current.grad_fn is not None,
        "gradient without create_graph requires grad": plain.requires_grad,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(higher_order())
