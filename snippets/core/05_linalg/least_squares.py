"""Least squares: fitting a polynomial

From torch-tour core/05, Linear algebra. Runs on its own; needs torch.

Generated from src/torch_tour/core/t05_linalg.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

LA = torch.linalg


def least_squares(
    points: int = 30, degree: int = 3, noise: float = 0.2, seed: int = 0
) -> dict[str, Any]:
    """Fit a polynomial to noisy samples with `lstsq` on a Vandermonde matrix.

    With more equations than unknowns there is no exact solution; least squares
    finds the coefficients with the smallest squared residual.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.linspace(-1, 1, points, dtype=torch.float64)
    truth = torch.sin(3 * x)
    y = truth + noise * torch.randn(points, dtype=torch.float64, generator=g)

    # linalg.vander puts 1, x, x², ... in the columns (increasing powers,
    # unlike torch.vander): one column per coefficient.
    design = LA.vander(x, N=degree + 1)
    fit = LA.lstsq(design, y.unsqueeze(1))
    coefficients = fit.solution.squeeze(1)

    # The same answer from the pseudo-inverse, and from the normal equations.
    # The normal equations square the condition number, so they lose twice as
    # many digits; lstsq works on the design matrix itself.
    via_pinv = LA.pinv(design) @ y
    via_normal = LA.solve(design.mT @ design, design.mT @ y)

    dense = torch.linspace(-1, 1, 200, dtype=torch.float64)
    return {
        "x": x,
        "y": y,
        "dense x": dense,
        "fit": LA.vander(dense, N=degree + 1) @ coefficients,
        "truth": torch.sin(3 * dense),
        "coefficients (constant first)": coefficients,
        "design matrix shape": tuple(design.shape),
        "rank reported by lstsq": fit.rank.item(),
        "rms residual": (design @ coefficients - y).square().mean().sqrt().item(),
        "pinv(X) @ y agrees": bool(torch.allclose(via_pinv, coefficients, atol=1e-6)),
        "normal equations agree": bool(torch.allclose(via_normal, coefficients, atol=1e-6)),
        "cond(X)": LA.cond(design).item(),
        "cond(XᵀX)": LA.cond(design.mT @ design).item(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(least_squares())
