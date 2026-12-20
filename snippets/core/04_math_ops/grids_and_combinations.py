"""Grids and combinations

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def grids_and_combinations(n: int = 3) -> dict[str, Any]:
    """Build coordinate grids and enumerate pairs."""
    xs, ys = torch.arange(n), torch.arange(2) * 10
    # meshgrid has two conventions and a warning if you do not choose:
    # "ij" (matrix indexing) puts xs along rows, "xy" (plotting) along columns.
    row_ij, col_ij = torch.meshgrid(xs, ys, indexing="ij")
    x_xy, y_xy = torch.meshgrid(xs, ys, indexing="xy")
    lower = torch.tril_indices(n, n)
    upper = torch.triu_indices(n, n, offset=1)
    return {
        "meshgrid(xs, ys, indexing='ij')[0]": row_ij,
        "meshgrid(xs, ys, indexing='ij')[1]": col_ij,
        "meshgrid(xs, ys, indexing='xy')[0]": x_xy,
        "meshgrid(xs, ys, indexing='xy')[1]": y_xy,
        # Every pairing of the inputs, one row each.
        "cartesian_prod(xs, ys)": torch.cartesian_prod(xs, ys),
        # Unordered pairs of distinct elements...
        "combinations(xs, r=2)": torch.combinations(xs, r=2),
        # ...or allowing an element to pair with itself.
        "combinations(xs, r=2, with_replacement=True)": torch.combinations(
            xs, r=2, with_replacement=True
        ),
        # Row and column indices of a triangle, ready for advanced indexing.
        "tril_indices(n, n)": lower,
        "triu_indices(n, n, offset=1)": upper,
        "number of strictly upper entries": upper.shape[1],
        # vander stacks powers of x as columns: the design matrix of a polynomial fit.
        "vander([1, 2, 3], N=3)": torch.vander(torch.tensor([1, 2, 3]), N=3),
        "vander(..., increasing=True)": torch.vander(torch.tensor([1, 2, 3]), N=3, increasing=True),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(grids_and_combinations())
