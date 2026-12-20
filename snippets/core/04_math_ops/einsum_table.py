"""einsum, tensordot and kron

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def einsum_table() -> list[dict[str, Any]]:
    """Index notation for sums of products, checked against the named function.

    Read `"ij,jk->ik"` as: multiply `a[i, j] * b[j, k]` and sum over every index
    that does not appear after the arrow (here `j`).
    """
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(3, 4, generator=g), torch.randn(4, 5, generator=g)
    s = torch.randn(4, 4, generator=g)
    u, v = torch.randn(4, generator=g), torch.randn(4, generator=g)
    p, q = torch.randn(2, 3, 4, generator=g), torch.randn(2, 4, 5, generator=g)
    t, t2 = torch.randn(3, 4, 5, generator=g), torch.randn(4, 5, 3, generator=g)
    cases = {
        "ij->ji": (torch.einsum("ij->ji", a), a.T, "a.T"),
        "ij->": (torch.einsum("ij->", a), a.sum(), "a.sum()"),
        "ij->j": (torch.einsum("ij->j", a), a.sum(dim=0), "a.sum(dim=0)"),
        "ii->": (torch.einsum("ii->", s), torch.trace(s), "trace(s)"),
        "ii->i": (torch.einsum("ii->i", s), torch.diagonal(s), "diagonal(s)"),
        "i,i->": (torch.einsum("i,i->", u, v), torch.dot(u, v), "dot(u, v)"),
        "i,j->ij": (torch.einsum("i,j->ij", u, v), torch.outer(u, v), "outer(u, v)"),
        "ij,j->i": (torch.einsum("ij,j->i", a, u), a @ u, "a @ u"),
        "ij,jk->ik": (torch.einsum("ij,jk->ik", a, b), a @ b, "a @ b"),
        "bij,bjk->bik": (torch.einsum("bij,bjk->bik", p, q), torch.bmm(p, q), "bmm(p, q)"),
        # An ellipsis stands for any number of leading (batch) dimensions.
        "...ij->...ji": (torch.einsum("...ij->...ji", p), p.mT, "p.mT"),
        "ij,ij->ij": (torch.einsum("ij,ij->ij", a, a), a * a, "a * a"),
        # tensordot contracts the last dims of the first with the first of the second.
        "ijk,jkl->il": (
            torch.einsum("ijk,jkl->il", t, t2),
            torch.tensordot(t, t2, dims=2),
            "tensordot(t, t2, dims=2)",
        ),
        "ijk,kl->ijl": (
            torch.einsum("ijk,kl->ijl", p, b),
            torch.tensordot(p, b, dims=([2], [0])),
            "tensordot(p, b, dims=([2], [0]))",
        ),
        # kron is the outer product laid out as one big matrix.
        "ij,kl->ikjl (reshaped)": (
            torch.einsum("ij,kl->ikjl", s[:2, :2], a[:2, :3]).reshape(4, 6),
            torch.kron(s[:2, :2], a[:2, :3]),
            "kron(s2, a2)",
        ),
    }
    return [
        {
            "einsum": expression,
            "same as": name,
            "result shape": tuple(left.shape),
            "agree": bool(torch.allclose(left, right, atol=1e-5)),
        }
        for expression, (left, right, name) in cases.items()
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(einsum_table())
