"""Conditioning: how much accuracy a solve can lose

From torch-tour core/05, Linear algebra. Runs on its own; needs torch.

Generated from src/torch_tour/core/t05_linalg.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

LA = torch.linalg


def conditioning(n: int = 12, seed: int = 0) -> dict[str, Any]:
    """Solve A x = b for matrices of growing condition number, in float32 and float64.

    Rule of thumb: the relative error is of the order of `cond(A) * eps`,
    usually somewhat below it. Once the condition number nears 1/eps (about 1e7
    for float32, 1e16 for float64) no digit of the answer can be trusted,
    however good the solver.
    """
    g = torch.Generator().manual_seed(seed)
    # Orthogonal factors from QR of random matrices; the singular values in
    # between set the condition number exactly.
    u = LA.qr(torch.randn(n, n, dtype=torch.float64, generator=g)).Q
    v = LA.qr(torch.randn(n, n, dtype=torch.float64, generator=g)).Q
    x_true = torch.ones(n, dtype=torch.float64)

    targets, measured, error32, error64 = [], [], [], []
    for exponent in range(0, 15, 2):
        singular = torch.logspace(0, -exponent, n, dtype=torch.float64)
        a = u @ torch.diag(singular) @ v.mT
        b = a @ x_true
        targets.append(10.0**exponent)
        measured.append(LA.cond(a).item())
        for dtype, errors in ((torch.float32, error32), (torch.float64, error64)):
            x = LA.solve(a.to(dtype), b.to(dtype)).double()
            errors.append((LA.vector_norm(x - x_true) / LA.vector_norm(x_true)).item())
    return {
        "condition number": targets,
        "cond(A) measured": measured,
        "relative error float32": error32,
        "relative error float64": error64,
        "eps float32": torch.finfo(torch.float32).eps,
        "eps float64": torch.finfo(torch.float64).eps,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(conditioning())
