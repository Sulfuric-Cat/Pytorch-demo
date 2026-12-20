"""Tensor inverses: tensorinv and tensorsolve

From torch-tour core/05, Linear algebra. Runs on its own; needs torch.

Generated from src/torch_tour/core/t05_linalg.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

LA = torch.linalg


def tensor_operations() -> dict[str, Any]:
    """Inverting a linear map whose input and output are tensors, not vectors.

    A tensor of shape (2, 3, 6) can be read as a linear map from vectors of
    length 6 to (2, 3) arrays. These functions flatten the index groups, solve
    the ordinary matrix problem and restore the shapes.
    """
    g = torch.Generator().manual_seed(0)
    a = torch.randn(2, 3, 6, dtype=torch.float64, generator=g)
    b = torch.randn(2, 3, dtype=torch.float64, generator=g)

    # ind=2: the first two dims are the "rows", the rest the "columns".
    inverse = LA.tensorinv(a, ind=2)
    x = LA.tensorsolve(a, b)
    return {
        "A.shape": tuple(a.shape),
        "tensorinv(A, ind=2).shape": tuple(inverse.shape),
        # Contracting A with its inverse over the row indices gives the identity.
        "tensordot(Ainv, A, dims=2) == I": bool(
            torch.allclose(
                torch.tensordot(inverse, a, dims=2), torch.eye(6, dtype=torch.float64), atol=1e-10
            )
        ),
        "same as inv(A.reshape(6, 6)).reshape(6, 2, 3)": bool(
            torch.allclose(inverse, LA.inv(a.reshape(6, 6)).reshape(6, 2, 3))
        ),
        "tensorsolve(A, B).shape": tuple(x.shape),
        "tensordot(A, X, dims=1) == B": bool(torch.allclose(torch.tensordot(a, x, dims=1), b)),
        "same as solve(A.reshape(6, 6), B.reshape(6))": bool(
            torch.allclose(x, LA.solve(a.reshape(6, 6), b.reshape(6)))
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(tensor_operations())
