"""BLAS products of the torch namespace

From torch-tour core/05, Linear algebra. Runs on its own; needs torch.

Generated from src/torch_tour/core/t05_linalg.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def blas_products() -> list[dict[str, Any]]:
    """The fixed-shape products and their fused "add" forms.

    `matmul` (the `@` operator) covers all of these by dispatching on the
    number of dimensions. The specific names fail loudly on an unexpected
    shape, which makes them good assertions.
    """
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(2, 3, generator=g), torch.randn(3, 4, generator=g)
    v, w = torch.randn(3, generator=g), torch.randn(4, generator=g)
    p, q = torch.randn(5, 2, 3, generator=g), torch.randn(5, 3, 4, generator=g)
    m = torch.randn(2, 4, generator=g)
    z = torch.tensor([1.0 + 1.0j, 2.0 - 1.0j])
    cases = {
        "mm(A, B)": (torch.mm(a, b), a @ b, "matrix × matrix"),
        "mv(A, v)": (torch.mv(a, v), a @ v, "matrix × vector"),
        "bmm(P, Q)": (torch.bmm(p, q), p @ q, "batch of matrix × matrix, no broadcasting"),
        "matmul(P, B)": (torch.matmul(p, b), p @ b, "broadcasts B over the batch"),
        "dot(v, v)": (torch.dot(v, v), (v * v).sum(), "1-D only, no conjugation"),
        # vdot conjugates its first argument; dot does not.
        "vdot(z, z)": (torch.vdot(z, z), (z.conj() * z).sum(), "conjugates the first vector"),
        "dot(z, z)": (torch.dot(z, z), (z * z).sum(), "no conjugation"),
        # inner contracts the last dim of both; for matrices it is A @ B.T.
        "inner(A, A)": (torch.inner(a, a), a @ a.T, "contracts the last dims"),
        "outer(v, w)": (torch.outer(v, w), v[:, None] * w[None, :], "column × row"),
        # The add* forms compute beta * M + alpha * (product) in one BLAS call.
        "addmm(M, A, B, beta=0.5, alpha=2)": (
            torch.addmm(m, a, b, beta=0.5, alpha=2),
            0.5 * m + 2 * (a @ b),
            "beta M + alpha A B",
        ),
        "addmv(M[:, 0], A, v)": (torch.addmv(m[:, 0], a, v), m[:, 0] + a @ v, "u + A v"),
        "addr(M.T[:3], v, w[:2])": (
            torch.addr(m.T[:3], v, w[:2]),
            m.T[:3] + torch.outer(v, w[:2]),
            "M + v ⊗ w",
        ),
        "baddbmm(zeros, P, Q)": (
            torch.baddbmm(torch.zeros(5, 2, 4), p, q),
            p @ q,
            "per batch element: M_i + P_i Q_i",
        ),
        # addbmm sums the batch of products into one matrix.
        "addbmm(M, P, Q)": (
            torch.addbmm(m, p, q),
            m + (p @ q).sum(dim=0),
            "M + sum_i P_i Q_i",
        ),
    }
    return [
        {
            "call": call,
            "computes": meaning,
            "result shape": tuple(result.shape),
            "matches the plain expression": bool(torch.allclose(result, expected, atol=1e-5)),
        }
        for call, (result, expected, meaning) in cases.items()
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(blas_products())
