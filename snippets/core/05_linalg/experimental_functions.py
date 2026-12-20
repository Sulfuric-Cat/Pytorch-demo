"""Experimental: the *_ex functions and LDL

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


def experimental_functions(n: int = 4, seed: int = 0) -> dict[str, Any]:
    """Variants that report failure through an `info` tensor instead of raising.

    In a batch of a thousand matrices one singular member should not abort the
    other 999. The `_ex` functions return LAPACK's status per matrix (0 means
    success) and leave the decision to you. The docs mark them experimental.
    """
    good = _spd(n, seed)
    bad = -good  # negative definite: Cholesky must fail
    singular = torch.zeros(n, n, dtype=torch.float64)
    batch = torch.stack([good, bad, good])
    rhs = torch.ones(n, dtype=torch.float64)

    try:
        LA.cholesky(batch)
        raised = "no error"
    except LA.LinAlgError as err:
        raised = str(err)

    # LDL factors symmetric *indefinite* matrices, where Cholesky does not exist.
    indefinite = _random(n, seed)
    indefinite = indefinite + indefinite.mT
    ld, pivots = LA.ldl_factor(indefinite)
    x = LA.ldl_solve(ld, pivots, rhs.unsqueeze(1))
    return {
        "cholesky(batch with one bad matrix)": raised,
        # info > 0 names the leading minor that is not positive-definite.
        "cholesky_ex(batch).info": LA.cholesky_ex(batch).info.tolist(),
        "inv_ex(good).info": LA.inv_ex(good).info.item(),
        "inv_ex(zeros).info": LA.inv_ex(singular).info.item(),
        "solve_ex(good, b).info": LA.solve_ex(good, rhs).info.item(),
        "solve_ex(zeros, b).info": LA.solve_ex(singular, rhs).info.item(),
        "lu_factor_ex(zeros).info": LA.lu_factor_ex(singular).info.item(),
        # check_errors=True turns a nonzero info back into an exception.
        "cholesky_ex(good, check_errors=True).info": LA.cholesky_ex(
            good, check_errors=True
        ).info.item(),
        "the matrix is indefinite (eigenvalues of both signs)": bool(
            LA.eigvalsh(indefinite).min() < 0 < LA.eigvalsh(indefinite).max()
        ),
        "ldl_factor(indefinite).LD.shape": tuple(ld.shape),
        "ldl_factor pivots": pivots.tolist(),
        "ldl_factor_ex(indefinite).info": LA.ldl_factor_ex(indefinite).info.item(),
        "ldl_solve residual": (
            LA.vector_norm(indefinite @ x.squeeze(1) - rhs) / LA.vector_norm(rhs)
        ).item(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(experimental_functions())
