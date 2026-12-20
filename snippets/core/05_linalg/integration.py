"""Numerical integration: trapezoid

From torch-tour core/05, Linear algebra. Runs on its own; needs torch.

Generated from src/torch_tour/core/t05_linalg.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def integration(points: int = 11) -> dict[str, Any]:
    """Integrate sampled values with the trapezoid rule, in one go or cumulatively.

    The docs list these with the BLAS/LAPACK operations. The error of the rule
    shrinks with the square of the spacing.
    """
    x = torch.linspace(0, torch.pi, points, dtype=torch.float64)
    y = torch.sin(x)
    total = torch.trapezoid(y, x=x)
    # Uneven sample positions are fine when x is given.
    uneven = torch.tensor([0.0, 0.1, 0.5, 2.0, torch.pi], dtype=torch.float64)
    errors = {}
    for n in (5, 9, 17, 33, 65):
        grid = torch.linspace(0, torch.pi, n, dtype=torch.float64)
        errors[n] = abs(torch.trapezoid(torch.sin(grid), x=grid).item() - 2.0)
    return {
        "x": x,
        "sin(x)": y,
        # One element shorter than the input: the integral up to each sample after the first.
        "cumulative_trapezoid(sin(x), x)": torch.cumulative_trapezoid(y, x=x),
        "exact running integral 1 - cos(x)": 1 - torch.cos(x),
        "trapezoid(sin(x), x)  (exact: 2)": total.item(),
        # Without x the samples are taken to be dx apart (1 by default).
        "trapezoid([1, 2, 3])": torch.trapezoid(torch.tensor([1.0, 2.0, 3.0])).item(),
        "trapezoid([1, 2, 3], dx=0.5)": torch.trapezoid(
            torch.tensor([1.0, 2.0, 3.0]), dx=0.5
        ).item(),
        "trapz is the same function": bool(torch.equal(torch.trapz(y, x=x), total)),
        "on uneven samples": torch.trapezoid(torch.sin(uneven), x=uneven).item(),
        "error by number of points": errors,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(integration())
