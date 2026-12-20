"""Comparisons

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def comparisons() -> dict[str, Any]:
    """Elementwise comparisons, whole-tensor equality, tolerance and special values."""
    a = torch.tensor([1.0, 2.0, 3.0, torch.nan])
    b = torch.tensor([1.0, 5.0, 2.0, torch.nan])
    special = torch.tensor([1.0, torch.inf, -torch.inf, torch.nan])
    tenth = torch.tensor(0.1, dtype=torch.float64)
    return {
        # Elementwise: a bool tensor of the broadcast shape. Every comparison
        # with nan is False, except ne.
        "eq(a, b)   a == b": torch.eq(a, b).tolist(),
        "ne(a, b)   a != b": torch.ne(a, b).tolist(),
        "lt(a, b)   a < b": torch.lt(a, b).tolist(),
        "le(a, b)   a <= b": torch.le(a, b).tolist(),
        "gt(a, b)   a > b": torch.gt(a, b).tolist(),
        "ge(a, b)   a >= b": torch.ge(a, b).tolist(),
        # equal answers with one Python bool: same shape and same elements.
        "equal(a, a.clone())  (contains nan)": torch.equal(a, a.clone()),
        "equal(a[:3], a[:3].clone())": torch.equal(a[:3], a[:3].clone()),
        # Floats that should be equal rarely are: compare with a tolerance.
        "0.1 + 0.2 == 0.3  (float64)": bool(tenth + 0.2 == 0.3),
        "isclose(0.1 + 0.2, 0.3)": torch.isclose(tenth + 0.2, torch.tensor(0.3).double()).item(),
        # |a - b| <= atol + rtol * |b|; nan only matches nan with equal_nan=True.
        "isclose(a, b)": torch.isclose(a, b).tolist(),
        "isclose(a, b, equal_nan=True)": torch.isclose(a, b, equal_nan=True).tolist(),
        "allclose(a, a)": torch.allclose(a, a),
        "allclose(a, a, equal_nan=True)": torch.allclose(a, a, equal_nan=True),
        # Tests for the special values.
        "isfinite": torch.isfinite(special).tolist(),
        "isinf": torch.isinf(special).tolist(),
        "isposinf": torch.isposinf(special).tolist(),
        "isneginf": torch.isneginf(special).tolist(),
        "isnan": torch.isnan(special).tolist(),
        "isreal([1+0j, 1+1j])": torch.isreal(torch.tensor([1 + 0j, 1 + 1j])).tolist(),
        # Set membership, elementwise.
        "isin([1, 2, 3, 4], [2, 4, 6])": torch.isin(
            torch.tensor([1, 2, 3, 4]), torch.tensor([2, 4, 6])
        ).tolist(),
        # maximum/minimum propagate nan; fmax/fmin prefer the number.
        "maximum(a, b)": torch.maximum(a, b).tolist(),
        "minimum(a, b)": torch.minimum(a, b).tolist(),
        "fmax(a, [0, 0, 0, 0])": torch.fmax(a, torch.zeros(4)).tolist(),
        "fmin(a, [0, 0, 0, 0])": torch.fmin(a, torch.zeros(4)).tolist(),
        "maximum(a, [0, 0, 0, 0])": torch.maximum(a, torch.zeros(4)).tolist(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(comparisons())
