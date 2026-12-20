"""Every activation with its derivative

From torch-tour core/21, Activations, normalization, dropout and linear layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t21_activations_norms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def _activation_table(
    negative_slope: float,
    alpha: float,
    beta: float,
    limit: float,
    lambd: float,
    threshold: float,
    approximate: str,
    prelu_init: float,
) -> list[tuple[str, str, nn.Module, Any]]:
    """(family, label, layer, functional form) for every element-wise activation."""
    prelu = nn.PReLU(init=prelu_init)
    # In eval mode RReLU uses the fixed slope (lower + upper) / 2; its random
    # training behaviour is shown in `parametric_and_inplace`.
    rrelu = nn.RReLU().eval()
    return [
        ("rectifiers", "ReLU", nn.ReLU(), F.relu),
        ("rectifiers", "ReLU6", nn.ReLU6(), F.relu6),
        (
            "rectifiers",
            f"LeakyReLU({negative_slope:g})",
            nn.LeakyReLU(negative_slope),
            lambda x: F.leaky_relu(x, negative_slope),
        ),
        (
            "rectifiers",
            f"PReLU(init={prelu_init:g})",
            prelu,
            lambda x: F.prelu(x, prelu.weight),
        ),
        (
            "rectifiers",
            "RReLU (eval)",
            rrelu,
            lambda x: F.rrelu(x, rrelu.lower, rrelu.upper, training=False),
        ),
        (
            "rectifiers",
            f"Threshold({threshold:g}, -1)",
            nn.Threshold(threshold, -1.0),
            lambda x: F.threshold(x, threshold, -1.0),
        ),
        ("smooth rectifiers", f"ELU({alpha:g})", nn.ELU(alpha), lambda x: F.elu(x, alpha)),
        ("smooth rectifiers", f"CELU({alpha:g})", nn.CELU(alpha), lambda x: F.celu(x, alpha)),
        ("smooth rectifiers", "SELU", nn.SELU(), F.selu),
        (
            "smooth rectifiers",
            f"GELU({approximate})",
            nn.GELU(approximate=approximate),
            lambda x: F.gelu(x, approximate=approximate),
        ),
        ("smooth rectifiers", "SiLU", nn.SiLU(), F.silu),
        ("smooth rectifiers", "Mish", nn.Mish(), F.mish),
        (
            "smooth rectifiers",
            f"Softplus(beta={beta:g})",
            nn.Softplus(beta=beta),
            lambda x: F.softplus(x, beta=beta),
        ),
        ("smooth rectifiers", "Hardswish", nn.Hardswish(), F.hardswish),
        ("squashing", "Sigmoid", nn.Sigmoid(), F.sigmoid),
        ("squashing", "Hardsigmoid", nn.Hardsigmoid(), F.hardsigmoid),
        ("squashing", "Tanh", nn.Tanh(), F.tanh),
        (
            "squashing",
            f"Hardtanh(±{limit:g})",
            nn.Hardtanh(-limit, limit),
            lambda x: F.hardtanh(x, -limit, limit),
        ),
        ("squashing", "Softsign", nn.Softsign(), F.softsign),
        ("squashing", "LogSigmoid", nn.LogSigmoid(), F.logsigmoid),
        (
            "shrinkage",
            f"Hardshrink({lambd:g})",
            nn.Hardshrink(lambd),
            lambda x: F.hardshrink(x, lambd),
        ),
        (
            "shrinkage",
            f"Softshrink({lambd:g})",
            nn.Softshrink(lambd),
            lambda x: F.softshrink(x, lambd),
        ),
        ("shrinkage", "Tanhshrink", nn.Tanhshrink(), F.tanhshrink),
    ]


def activation_gallery(
    negative_slope: float = 0.1,
    alpha: float = 1.0,
    beta: float = 1.0,
    limit: float = 1.0,
    lambd: float = 0.5,
    threshold: float = 1.0,
    approximate: str = "none",
    prelu_init: float = 0.25,
    x_range: float = 7.0,
    points: int = 201,
) -> dict[str, Any]:
    """Each element-wise activation on a grid, with the derivative autograd computes.

    The derivative is the part that matters for training: where it is zero no
    gradient passes (dead ReLU units, saturated sigmoids), where it exceeds one
    signals can grow. Plotting it next to the function makes both visible.
    """
    table = _activation_table(
        negative_slope, alpha, beta, limit, lambd, threshold, approximate, prelu_init
    )
    grid = torch.linspace(-x_range, x_range, points)
    families: dict[str, dict[str, dict[str, list[float]]]] = {}
    summary = []
    for family, label, layer, functional in table:
        x = grid.clone().requires_grad_()
        y = layer(x)
        # Each output depends on one input only, so the gradient of the sum is
        # the element-wise derivative: one backward pass gives the whole curve.
        (dy,) = torch.autograd.grad(y.sum(), x)
        y = y.detach()
        families.setdefault(family, {})[label] = {"f(x)": y.tolist(), "f'(x)": dy.tolist()}
        summary.append(
            {
                "activation": label,
                "family": family,
                "min": float(y.min()),
                "max": float(y.max()),
                "f(0)": float(layer(torch.zeros(1)).item()),
                # Share of the grid where no gradient passes at all.
                "zero-gradient share": float((dy == 0).float().mean()),
                "max slope": float(dy.max()),
                "monotonic": bool((y[1:] >= y[:-1] - 1e-6).all()),
                "functional == module": bool(torch.allclose(functional(grid), y)),
            }
        )
    return {"x": grid.tolist(), "families": families, "summary": summary}


if __name__ == "__main__":
    from pprint import pprint

    pprint(activation_gallery())
