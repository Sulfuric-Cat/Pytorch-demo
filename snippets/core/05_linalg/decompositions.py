"""Decompositions as factors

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


def decompose(kind: str, n: int, seed: int) -> dict[str, Any]:
    """Run one decomposition and describe it: factors, identity, checks."""
    eye = torch.eye(n, dtype=torch.float64)
    if kind == "cholesky":
        # Only for symmetric positive-definite matrices. Half the cost of LU.
        a = _spd(n, seed)
        lower = LA.cholesky(a)
        return {
            "A": a,
            "identity": "A = L Lᵀ",
            "factors": {"L": lower, "Lᵀ": lower.mT},
            "product": lower @ lower.mT,
            "checks": {"L is lower triangular": bool((lower.triu(1) == 0).all())},
        }
    if kind == "qr":
        # Any matrix. Q has orthonormal columns, R is upper triangular.
        a = _random(n, seed, m=n + 2)
        q, r = LA.qr(a)  # mode="reduced": Q is (m, n). "complete" gives (m, m).
        return {
            "A": a,
            "identity": "A = Q R",
            "factors": {"Q": q, "R": r},
            "product": q @ r,
            "checks": {
                "QᵀQ = I": bool(torch.allclose(q.mT @ q, eye, atol=1e-12)),
                "R is upper triangular": bool((r.tril(-1) == 0).all()),
                "Q shape with mode='complete'": tuple(LA.qr(a, mode="complete").Q.shape),
            },
        }
    if kind == "lu":
        # Any square matrix: Gaussian elimination with row swaps recorded in P.
        a = _random(n, seed)
        p, lower, upper = LA.lu(a)
        return {
            "A": a,
            "identity": "A = P L U",
            "factors": {"P": p, "L": lower, "U": upper},
            "product": p @ lower @ upper,
            "checks": {
                "P is a permutation": bool(((p == 0) | (p == 1)).all() and (p.sum(0) == 1).all()),
                "L has a unit diagonal": bool((lower.diagonal() == 1).all()),
            },
        }
    if kind == "eigh":
        # Symmetric (Hermitian) matrices: real eigenvalues in ascending order,
        # orthonormal eigenvectors. Always prefer eigh to eig when it applies.
        a = _random(n, seed)
        a = (a + a.mT) / 2
        values, vectors = LA.eigh(a)
        return {
            "A": a,
            "identity": "A = Q Λ Qᵀ",
            "factors": {"Q": vectors, "Λ": torch.diag(values), "Qᵀ": vectors.mT},
            "product": vectors @ torch.diag(values) @ vectors.mT,
            "checks": {
                "eigenvalues ascending": bool((values.diff() >= 0).all()),
                "QᵀQ = I": bool(torch.allclose(vectors.mT @ vectors, eye, atol=1e-12)),
                "eigvalsh agrees": bool(torch.allclose(LA.eigvalsh(a), values)),
            },
        }
    if kind == "eig":
        # General square matrices: eigenvalues and eigenvectors are complex even
        # for real input, and the eigenvectors are not orthogonal.
        a = _random(n, seed)
        values, vectors = LA.eig(a)
        rebuilt = vectors @ torch.diag(values) @ LA.inv(vectors)
        return {
            "A": a,
            "identity": "A = V Λ V⁻¹  (complex; magnitudes shown)",
            "factors": {"|V|": vectors.abs(), "|Λ|": torch.diag(values).abs()},
            "product": rebuilt.real,
            "checks": {
                "eigenvalue dtype": str(values.dtype),
                "imaginary part of V Λ V⁻¹ is ~0": bool(rebuilt.imag.abs().max() < 1e-10),
                "A v = λ v for the first pair": bool(
                    torch.allclose(a.to(vectors.dtype) @ vectors[:, 0], values[0] * vectors[:, 0])
                ),
                "eigvals agrees": bool(torch.allclose(LA.eigvals(a), values)),
            },
        }
    if kind == "svd":
        # Any matrix. Singular values are real, non-negative and descending.
        a = _random(n, seed, m=n + 2)
        u, s, vh = LA.svd(a, full_matrices=False)
        return {
            "A": a,
            "identity": "A = U Σ Vᴴ",
            "factors": {"U": u, "Σ": torch.diag(s), "Vᴴ": vh},
            "product": u @ torch.diag(s) @ vh,
            "checks": {
                "singular values descending": bool((s.diff() <= 0).all()),
                "svdvals agrees": bool(torch.allclose(LA.svdvals(a), s)),
                # The default returns square U; full_matrices=False the thin one.
                "U shape with full_matrices=True": tuple(LA.svd(a).U.shape),
            },
        }
    if kind == "polar":
        # A rotation (or reflection) times a symmetric stretch. U is the closest
        # orthogonal matrix to A, which is what "orthogonalise this" asks for.
        a = _random(n, seed)
        u, h = LA.polar(a)
        return {
            "A": a,
            "identity": "A = U H",
            "factors": {"U": u, "H": h},
            "product": u @ h,
            "checks": {
                "UᵀU = I": bool(torch.allclose(u.mT @ u, eye, atol=1e-10)),
                "H is symmetric": bool(torch.allclose(h, h.mT, atol=1e-10)),
                "H is positive semi-definite": bool((LA.eigvalsh(h) > -1e-10).all()),
            },
        }
    raise ValueError(f"unknown decomposition {kind!r}")


DECOMPOSITIONS = ("cholesky", "qr", "lu", "eigh", "eig", "svd", "polar")


def decompositions(kind: str = "qr", n: int = 5, seed: int = 0) -> dict[str, Any]:
    """Factor a matrix, multiply the factors back and measure what was lost.

    A decomposition rewrites a matrix as a product of matrices with structure
    (triangular, orthogonal, diagonal) that makes solving, inverting or
    analysing cheap. The reconstruction error should be near machine precision.
    """
    if kind not in DECOMPOSITIONS:
        raise ValueError(f"kind must be one of {DECOMPOSITIONS}")
    out = decompose(kind, n, seed)
    a, product = out.pop("A"), out.pop("product")
    # Relative error in the Frobenius norm: independent of the matrix's scale.
    error = (LA.matrix_norm(product - a) / LA.matrix_norm(a)).item()
    return {"kind": kind, "A": a, **out, "reconstruction error": error, "choices": DECOMPOSITIONS}


if __name__ == "__main__":
    from pprint import pprint

    pprint(decompositions())
