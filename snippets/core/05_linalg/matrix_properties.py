"""Matrix properties

From torch-tour core/05, Linear algebra. Runs on its own; needs torch.

Generated from src/torch_tour/core/t05_linalg.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from typing import Any

import torch

LA = torch.linalg


def _random(n: int, seed: int, m: int | None = None) -> torch.Tensor:
    """A reproducible random matrix in float64."""
    # float64 throughout: reconstruction errors then sit near 1e-15 and show the
    # algorithm, not float32 rounding.
    g = torch.Generator().manual_seed(seed)
    return torch.randn(m or n, n, dtype=torch.float64, generator=g)


def matrix_properties(n: int = 4, seed: int = 0) -> dict[str, Any]:
    """Numbers that summarise a square matrix: determinant, rank, condition number.

    The matrix is random, then its last row is replaced by the sum of the first
    two in a second copy, to show what the same functions say about a singular matrix.
    """
    a = _random(n, seed)
    singular = a.clone()
    singular[-1] = a[0] + a[1]
    sign, logabsdet = LA.slogdet(a)
    return {
        "det(A)": LA.det(a).item(),
        # slogdet returns sign and log|det| separately. The determinant of a
        # large matrix overflows or underflows long before its logarithm does.
        "slogdet(A)": (sign.item(), round(logabsdet.item(), 6)),
        "sign * exp(logabsdet)": (sign * logabsdet.exp()).item(),
        "det(A @ A) == det(A) ** 2": math.isclose(
            LA.det(a @ a).item(), LA.det(a).item() ** 2, rel_tol=1e-9
        ),
        # The rank counts singular values above a tolerance, not exact zeros.
        "matrix_rank(A)": LA.matrix_rank(a).item(),
        "matrix_rank(singular)": LA.matrix_rank(singular).item(),
        "det(singular)": LA.det(singular).item(),
        # cond is the ratio of the largest to the smallest singular value: how
        # much a relative error in b can grow in the solution of A x = b.
        "cond(A)": LA.cond(a).item(),
        "svdvals(A).max() / svdvals(A).min()": (LA.svdvals(a).max() / LA.svdvals(a).min()).item(),
        "cond(singular)": LA.cond(singular).item(),
        # linalg.diagonal reads the diagonal of the *last two* dimensions,
        # which is what a batch of matrices needs; torch.diagonal defaults to the first two.
        "linalg.diagonal(zeros(2, 3, 3)).shape": tuple(LA.diagonal(torch.zeros(2, 3, 3)).shape),
        "torch.diagonal(zeros(2, 3, 3)).shape": tuple(torch.diagonal(torch.zeros(2, 3, 3)).shape),
        "sum of eigenvalues == trace": math.isclose(
            LA.eigvals(a).sum().real.item(), LA.diagonal(a).sum().item(), rel_tol=1e-9
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(matrix_properties())
