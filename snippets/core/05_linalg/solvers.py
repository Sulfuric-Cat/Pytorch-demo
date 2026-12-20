"""Solving linear systems

From torch-tour core/05, Linear algebra. Runs on its own; needs torch.

Generated from src/torch_tour/core/t05_linalg.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

LA = torch.linalg


def _random(n: int, seed: int, m: int | None = None) -> torch.Tensor:
    """A reproducible random matrix in float64."""
    # float64 throughout: reconstruction errors then sit near 1e-15 and show the
    # algorithm, not float32 rounding.
    g = torch.Generator().manual_seed(seed)
    return torch.randn(m or n, n, dtype=torch.float64, generator=g)


def _spd(n: int, seed: int) -> torch.Tensor:
    """A symmetric positive-definite matrix: B B^T plus a ridge."""
    b = _random(n, seed)
    return b @ b.mT + n * torch.eye(n, dtype=torch.float64)


def solvers(n: int = 6, seed: int = 0) -> list[dict[str, Any]]:
    """Seven ways to solve A X = B for a symmetric positive-definite A.

    All agree here. They differ in what they assume about A, in cost, and in
    whether the factorization can be reused for another right-hand side.
    """
    a = _spd(n, seed)
    b = _random(2, seed + 1, m=n)  # two right-hand sides at once

    lu, pivots = LA.lu_factor(a)
    chol = LA.cholesky(a)
    q, r = LA.qr(a)
    methods = {
        # The default choice: LU with partial pivoting, nothing assumed about A.
        "solve(A, B)": LA.solve(a, b),
        # The same LU, kept: every further right-hand side costs only two
        # triangular solves.
        "lu_factor(A), then lu_solve(LU, pivots, B)": LA.lu_solve(lu, pivots, b),
        # For SPD matrices Cholesky is about twice as fast as LU and cannot
        # suffer from bad pivots.
        "cholesky(A), then cholesky_solve(B, L)": torch.cholesky_solve(b, chol),
        # What cholesky_solve does inside: forward then backward substitution.
        "two solve_triangular calls with L": LA.solve_triangular(
            chol.mT, LA.solve_triangular(chol, b, upper=False), upper=True
        ),
        # QR is slower but more stable for ill-conditioned A: R X = Qᵀ B.
        "qr(A), then solve_triangular(R, Qᵀ B)": LA.solve_triangular(r, q.mT @ b, upper=True),
        # lstsq also handles non-square and rank-deficient A.
        "lstsq(A, B).solution": LA.lstsq(a, b).solution,
        # Never needed for solving: slower and less accurate than solve.
        "inv(A) @ B": LA.inv(a) @ b,
    }
    rows = [
        {
            "method": name,
            "solution shape": tuple(x.shape),
            "residual |A X - B| / |B|": (LA.matrix_norm(a @ x - b) / LA.matrix_norm(b)).item(),
        }
        for name, x in methods.items()
    ]
    # left=False solves X A = B instead, without transposing by hand.
    x_right = LA.solve(a, b.mT, left=False)
    rows.append(
        {
            "method": "solve(A, Bᵀ, left=False)  solves X A = Bᵀ",
            "solution shape": tuple(x_right.shape),
            "residual |A X - B| / |B|": (
                LA.matrix_norm(x_right @ a - b.mT) / LA.matrix_norm(b)
            ).item(),
        }
    )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(solvers())
