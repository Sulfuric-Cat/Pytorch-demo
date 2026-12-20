"""Products

From torch-tour core/05, Linear algebra. Runs on its own; needs torch.

Generated from src/torch_tour/core/t05_linalg.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

LA = torch.linalg


def products() -> dict[str, Any]:
    """Matrix, vector and Householder products of `torch.linalg`."""
    g = torch.Generator().manual_seed(0)
    a, b, c = (
        torch.randn(10, 100, generator=g, dtype=torch.float64),
        torch.randn(100, 5, generator=g, dtype=torch.float64),
        torch.randn(5, 50, generator=g, dtype=torch.float64),
    )
    u = torch.tensor([1.0 + 2.0j, 3.0 - 1.0j])
    x, y = torch.tensor([1.0, 0.0, 0.0]), torch.tensor([0.0, 1.0, 0.0])

    # geqrf returns QR in LAPACK's compact form: R in the upper triangle,
    # Householder vectors below it, their scales in tau.
    m = torch.randn(5, 3, generator=g, dtype=torch.float64)
    compact, tau = torch.geqrf(m)
    q = LA.householder_product(compact, tau)
    return {
        # linalg.matmul is torch.matmul is the @ operator.
        "linalg.matmul(A, B) == A @ B": bool(torch.equal(LA.matmul(a, b), a @ b)),
        # multi_dot multiplies a chain in the cheapest order. Here (A B) C costs
        # 10*100*5 + 10*5*50 = 7500 multiplications, A (B C) 75000.
        "multi_dot([A, B, C]).shape": tuple(LA.multi_dot([a, b, c]).shape),
        "multi_dot == A @ B @ C": bool(torch.allclose(LA.multi_dot([a, b, c]), a @ b @ c)),
        # vecdot conjugates its first argument (the inner product of complex
        # vectors) and works along a dim, so it batches.
        "vecdot(u, u)": LA.vecdot(u, u),
        "(u.conj() * u).sum()": (u.conj() * u).sum(),
        "vecdot(ones(4, 3), ones(4, 3)).shape": tuple(
            LA.vecdot(torch.ones(4, 3), torch.ones(4, 3)).shape
        ),
        # linalg.cross works along the last dim by default.
        "cross(x, y)": LA.cross(x, y),
        "cross(y, x)": LA.cross(y, x),
        # householder_product (alias: torch.orgqr) turns the compact form into Q.
        "householder_product(geqrf(M)) == qr(M).Q": bool(torch.allclose(q, LA.qr(m).Q)),
        "orgqr is the same function": bool(torch.equal(torch.orgqr(compact, tau), q)),
        "Q has orthonormal columns": bool(
            torch.allclose(q.mT @ q, torch.eye(3, dtype=torch.float64), atol=1e-12)
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(products())
