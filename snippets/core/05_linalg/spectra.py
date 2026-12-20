"""Spectra: eigenvalues and singular values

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


def spectra(n: int = 80, seed: int = 0) -> dict[str, Any]:
    """Where eigenvalues live for three kinds of matrix.

    A general real matrix has complex eigenvalues in conjugate pairs (for a
    random one, scaled by 1/sqrt(n), they fill the unit disk). A symmetric
    matrix has real eigenvalues. Singular values are always real and >= 0.
    """
    a = _random(n, seed) / math.sqrt(n)
    symmetric = (a + a.mT) / math.sqrt(2)
    general = LA.eigvals(a)
    return {
        "eigvals(A) real part": general.real,
        "eigvals(A) imaginary part": general.imag,
        "largest |eigenvalue|": general.abs().max().item(),
        "eigvals dtype": str(general.dtype),
        "eigvalsh(symmetric)": LA.eigvalsh(symmetric),
        "eigvalsh dtype": str(LA.eigvalsh(symmetric).dtype),
        "svdvals(A)": LA.svdvals(a),
        # The singular values of A are the square roots of the eigenvalues of AᵀA.
        "svdvals(A)² == eigvalsh(AᵀA)": bool(
            torch.allclose(LA.svdvals(a) ** 2, LA.eigvalsh(a.mT @ a).flip(0), atol=1e-10)
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(spectra())
