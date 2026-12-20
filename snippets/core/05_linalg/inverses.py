"""Inverses and pseudo-inverses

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


def inverses(n: int = 4, seed: int = 0) -> dict[str, Any]:
    """`inv` for square full-rank matrices, `pinv` for everything else."""
    a = _random(n, seed)
    eye = torch.eye(n, dtype=torch.float64)
    inverse = LA.inv(a)

    tall = _random(2, seed, m=n)  # more rows than columns: no inverse exists
    pseudo = LA.pinv(tall)
    deficient = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=torch.float64)  # rank 1
    try:
        LA.inv(deficient)
        singular = "no error"
    except LA.LinAlgError as err:
        # LinAlgError subclasses RuntimeError, so older `except RuntimeError` still works.
        singular = str(err)
    return {
        "inv(A) @ A == I": bool(torch.allclose(inverse @ a, eye, atol=1e-10)),
        "matrix_power(A, -1) == inv(A)": bool(torch.allclose(LA.matrix_power(a, -1), inverse)),
        "torch.inverse is linalg.inv": bool(torch.equal(torch.inverse(a), inverse)),
        "inv(rank-1 matrix)": singular,
        "issubclass(LinAlgError, RuntimeError)": issubclass(LA.LinAlgError, RuntimeError),
        # The pseudo-inverse of a tall full-rank matrix is a left inverse only.
        "pinv(tall).shape": tuple(pseudo.shape),
        "pinv(tall) @ tall == I": bool(
            torch.allclose(pseudo @ tall, torch.eye(2, dtype=torch.float64), atol=1e-10)
        ),
        "tall @ pinv(tall) == I": bool(torch.allclose(tall @ pseudo, eye, atol=1e-10)),
        # pinv works where inv raises, and satisfies A A⁺ A = A.
        "pinv(rank-1 matrix)": LA.pinv(deficient),
        "A A⁺ A == A": bool(torch.allclose(deficient @ LA.pinv(deficient) @ deficient, deficient)),
        # hermitian=True uses the cheaper symmetric eigendecomposition.
        "pinv(S, hermitian=True) == pinv(S)": bool(
            torch.allclose(LA.pinv(deficient, hermitian=True), LA.pinv(deficient), atol=1e-10)
        ),
        "torch.pinverse is linalg.pinv": bool(torch.equal(torch.pinverse(tall), pseudo)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(inverses())
