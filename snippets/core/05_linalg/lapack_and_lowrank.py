"""LAPACK helpers and randomized low-rank methods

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


def lapack_and_lowrank(n: int = 5, seed: int = 0) -> dict[str, Any]:
    """The remaining LAPACK-style functions of the torch namespace.

    `torch.cholesky` and `torch.qr` were removed in 2.14; `torch.svd`,
    `torch.lu`, `torch.lu_solve`, `torch.triangular_solve`, `torch.ger` and
    `torch.chain_matmul` are deprecated. Their `torch.linalg` replacements are
    used in the other demos of this topic.
    """
    a = _spd(n, seed)
    b = _random(2, seed + 1, m=n)
    chol = LA.cholesky(a)
    lu, pivots = LA.lu_factor(a)
    p, lower, upper = torch.lu_unpack(lu, pivots)
    compact, tau = torch.geqrf(a)

    # A 60 x 40 matrix of rank 5 for the randomized methods, which never form a
    # full decomposition and therefore scale to matrices that do not fit one.
    torch.manual_seed(seed)  # svd_lowrank, pca_lowrank and lobpcg draw from the global generator
    low = torch.randn(60, 5, dtype=torch.float64) @ torch.randn(5, 40, dtype=torch.float64)
    u, s, v = torch.svd_lowrank(low, q=5)
    _, s_pca, v_pca = torch.pca_lowrank(low, q=3)
    centred = low - low.mean(dim=0)
    largest, vectors = torch.lobpcg(a, k=1)
    return {
        "cholesky_solve(B, L) == solve(A, B)": bool(
            torch.allclose(torch.cholesky_solve(b, chol), LA.solve(a, b))
        ),
        # The inverse of A from its Cholesky factor, without factoring again.
        "cholesky_inverse(L) == inv(A)": bool(
            torch.allclose(torch.cholesky_inverse(chol), LA.inv(a))
        ),
        # lu_factor packs L and U into one matrix; lu_unpack separates them.
        "lu_unpack(LU, pivots): P L U == A": bool(torch.allclose(p @ lower @ upper, a)),
        # ormqr multiplies by the Q of geqrf without ever building Q.
        "ormqr(geqrf(A), B) == Q @ B": bool(
            torch.allclose(torch.ormqr(compact, tau, b), LA.qr(a).Q @ b)
        ),
        # logdet is log(det(A)): nan when the determinant is negative, where
        # slogdet still works.
        "logdet(A)": torch.logdet(a).item(),
        "slogdet(A).logabsdet": torch.slogdet(a).logabsdet.item(),
        "logdet(-A[:3, :3])": torch.logdet(-a[:3, :3]).item(),
        "torch.det is linalg.det": bool(torch.equal(torch.det(a), LA.det(a))),
        # svd_lowrank: a randomized SVD that returns V, not Vᴴ.
        "svd_lowrank(M, q=5) shapes (U, S, V)": (tuple(u.shape), tuple(s.shape), tuple(v.shape)),
        "U S Vᵀ == M (M has rank 5)": bool(torch.allclose((u * s) @ v.mT, low, atol=1e-8)),
        # pca_lowrank centres the columns first; V holds the principal directions.
        "pca_lowrank(M, q=3) singular values": s_pca,
        "svdvals(M - column means)[:3]": LA.svdvals(centred)[:3],
        "pca_lowrank V shape": tuple(v_pca.shape),
        # lobpcg: an iterative solver for the k largest eigenpairs of a
        # symmetric positive-definite matrix, for when n is large and k small.
        "lobpcg(A, k=1) eigenvalue": largest.item(),
        "eigvalsh(A).max()": LA.eigvalsh(a).max().item(),
        "A v == λ v": bool(torch.allclose(a @ vectors, largest * vectors, atol=1e-4)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(lapack_and_lowrank())
