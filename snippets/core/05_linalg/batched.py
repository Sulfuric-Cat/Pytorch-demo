"""Batched linear algebra

From torch-tour core/05, Linear algebra. Runs on its own; needs torch.

Generated from src/torch_tour/core/t05_linalg.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

LA = torch.linalg


def batched(batch: int = 64, n: int = 3, seed: int = 0) -> dict[str, Any]:
    """Every `linalg` function treats leading dimensions as a batch of matrices.

    One call replaces a Python loop, and on an accelerator one kernel launch
    replaces thousands.
    """
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(batch, n, n, dtype=torch.float64, generator=g)
    b = torch.randn(batch, n, 2, dtype=torch.float64, generator=g)

    at_once = LA.solve(a, b)
    one_by_one = torch.stack([LA.solve(a[i], b[i]) for i in range(batch)])
    grid = torch.randn(5, 1, n, n, dtype=torch.float64, generator=g)
    many = torch.randn(4, n, 2, dtype=torch.float64, generator=g)
    return {
        "solve(A, B).shape for A (batch, n, n), B (batch, n, 2)": tuple(at_once.shape),
        "equals the loop": bool(torch.allclose(at_once, one_by_one, atol=1e-9)),
        "det(A).shape": tuple(LA.det(a).shape),
        "inv(A).shape": tuple(LA.inv(a).shape),
        "svdvals(A).shape": tuple(LA.svdvals(a).shape),
        "eigvals(A).shape": tuple(LA.eigvals(a).shape),
        "qr(A).Q.shape": tuple(LA.qr(a).Q.shape),
        "matrix_norm(A).shape": tuple(LA.matrix_norm(a).shape),
        # Batch dimensions broadcast like any others: 5 matrices against 4
        # right-hand sides gives all 20 solutions.
        "solve((5, 1, n, n), (4, n, 2)).shape": tuple(LA.solve(grid, many).shape),
        # A 2-D B with a batched A is read as a batch of vectors when it can be.
        "solve((batch, n, n), (batch, n)).shape": tuple(LA.solve(a, b[..., 0]).shape),
        # mT transposes the last two dims and so is the batch-safe transpose.
        "A.mT.shape": tuple(a.mT.shape),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(batched())
