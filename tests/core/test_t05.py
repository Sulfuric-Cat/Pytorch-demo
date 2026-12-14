"""Check that core/05 shows what its comments claim about linear algebra."""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from torch_tour.core import t05_linalg as topic


def test_matrix_properties():
    out = topic.matrix_properties(n=4, seed=0)
    sign, logabsdet = out["slogdet(A)"]
    assert sign * math.exp(logabsdet) == pytest.approx(out["det(A)"], rel=1e-5)
    assert out["matrix_rank(A)"] == 4 and out["matrix_rank(singular)"] == 3
    assert abs(out["det(singular)"]) < 1e-10
    assert out["cond(A)"] == pytest.approx(out["svdvals(A).max() / svdvals(A).min()"])
    assert out["cond(singular)"] > 1e12
    assert out["linalg.diagonal(zeros(2, 3, 3)).shape"] == (2, 3)
    assert out["torch.diagonal(zeros(2, 3, 3)).shape"] == (3, 2)


def test_norm_values():
    out = topic.norms(points=40)
    assert out["vector_norm"]["ord=2 (default)"] == 5.0
    assert out["vector_norm"]["ord=1"] == 7.0 and out["vector_norm"]["ord=inf"] == 4.0
    assert out["vector_norm"]["ord=0"] == 2.0
    m = out["matrix_norm"]
    assert m["ord=1"] == 6.0 and m["ord=inf"] == 7.0
    # nuclear >= Frobenius >= spectral for every matrix.
    assert m["ord='nuc'"] >= m["ord='fro' (default)"] >= m["ord=2"] >= m["ord=-2"]
    assert all(v is True for k, v in out["norm"].items() if "==" in k)
    for name, (x, y) in out["unit balls"].items():
        p = float(name.split("=")[1])
        norm = torch.linalg.vector_norm(torch.stack([x, y], dim=1), ord=p, dim=1)
        assert torch.allclose(norm, torch.ones_like(norm), atol=1e-5), name


@pytest.mark.parametrize("kind", topic.DECOMPOSITIONS)
def test_every_decomposition_reconstructs(kind):
    out = topic.decompositions(kind=kind, n=5, seed=1)
    assert out["reconstruction error"] < 1e-10
    assert all(v is True for v in out["checks"].values() if isinstance(v, bool)), out["checks"]
    assert set(out["factors"])


def test_decomposition_structure():
    qr = topic.decompositions("qr", n=4)
    assert qr["factors"]["Q"].shape == (6, 4) and qr["factors"]["R"].shape == (4, 4)
    assert qr["checks"]["Q shape with mode='complete'"] == (6, 6)
    assert topic.decompositions("eig")["checks"]["eigenvalue dtype"] == "torch.complex128"
    assert topic.decompositions("svd", n=4)["checks"]["U shape with full_matrices=True"] == (6, 6)
    with pytest.raises(ValueError):
        topic.decompositions("schur")


def test_spectra():
    out = topic.spectra(n=40, seed=0)
    imag = out["eigvals(A) imaginary part"]
    # Complex eigenvalues of a real matrix come in conjugate pairs.
    assert abs(float(imag.sum())) < 1e-9
    assert out["eigvalsh dtype"] == "torch.float64"
    assert (out["svdvals(A)"] >= 0).all() and (out["svdvals(A)"].diff() <= 0).all()
    assert out["svdvals(A)² == eigvalsh(AᵀA)"] is True
    # The spectral radius never exceeds the largest singular value.
    assert out["largest |eigenvalue|"] <= float(out["svdvals(A)"][0]) + 1e-9


def test_all_solvers_agree():
    rows = topic.solvers(n=6, seed=2)
    assert len(rows) == 8
    for row in rows:
        assert row["residual |A X - B| / |B|"] < 1e-10, row["method"]
    assert rows[-1]["solution shape"] == (2, 6)


def test_least_squares_fit():
    out = topic.least_squares(points=40, degree=3, noise=0.0)
    assert out["design matrix shape"] == (40, 4)
    assert out["pinv(X) @ y agrees"] is True and out["normal equations agree"] is True
    # The normal equations square the condition number.
    assert out["cond(XᵀX)"] == pytest.approx(out["cond(X)"] ** 2, rel=1e-6)
    # sin(3x) is odd: the even coefficients vanish.
    coefficients = out["coefficients (constant first)"]
    assert abs(coefficients[0]) < 1e-9 and abs(coefficients[2]) < 1e-9
    exact = topic.least_squares(points=40, degree=11, noise=0.0)
    assert exact["rms residual"] < out["rms residual"]


def test_conditioning_error_grows_with_condition_number():
    out = topic.conditioning(n=10, seed=0)
    e32, e64 = out["relative error float32"], out["relative error float64"]
    assert torch.allclose(
        torch.tensor(out["cond(A) measured"][:5]),
        torch.tensor(out["condition number"][:5]),
        rtol=1e-3,
    )
    assert e32[0] < 1e-5 and e64[0] < 1e-13
    # float64 keeps digits long after float32 has lost them all.
    assert e64[3] < 1e-8 < e32[3]
    assert e32[-1] > 1e-2 and e64[-1] > e64[0] * 1e6
    for cond, error in zip(out["condition number"], e64, strict=True):
        assert error <= 50 * cond * out["eps float64"]


def test_inverses():
    out = topic.inverses(n=4, seed=0)
    assert out["inv(A) @ A == I"] is True
    assert "singular" in out["inv(rank-1 matrix)"]
    assert out["issubclass(LinAlgError, RuntimeError)"] is True
    assert out["pinv(tall) @ tall == I"] is True and out["tall @ pinv(tall) == I"] is False
    assert out["A A⁺ A == A"] is True


def test_matrix_functions():
    out = topic.matrix_functions(degrees=90.0, power=3)
    assert out["is the rotation by theta"] is True
    assert torch.allclose(
        out["matrix_exp(theta * G)"], torch.tensor([[0.0, -1.0], [1.0, 0.0]]).double(), atol=1e-12
    )
    assert out["exp(A + B) == exp(A) exp(B) for non-commuting A, B"] is False
    assert out["exp(A + A) == exp(A) exp(A)"] is True
    assert out["matrix_power(A, 3)"].tolist() == [[15.0, 20.0], [20.0, 35.0]]
    assert out["equals A @ A @ ... @ A"] is True and out["X @ X == A"] is True
    assert out["torch.sqrt(A) @ torch.sqrt(A) == A"] is False
    # Rotation keeps lengths: every outline has the same perimeter.
    lengths = [
        float((x.diff() ** 2 + y.diff() ** 2).sqrt().sum()) for x, y in out["outlines"].values()
    ]
    assert max(lengths) - min(lengths) < 1e-9
    assert topic.matrix_functions(power=1)["equals A @ A @ ... @ A"] is True


def test_products_and_tensor_operations():
    out = topic.products()
    assert out["multi_dot == A @ B @ C"] is True
    assert out["vecdot(u, u)"] == out["(u.conj() * u).sum()"] == 15
    assert out["cross(x, y)"].tolist() == [0.0, 0.0, 1.0]
    assert out["householder_product(geqrf(M)) == qr(M).Q"] is True
    tensors = topic.tensor_operations()
    assert tensors["tensorinv(A, ind=2).shape"] == (6, 2, 3)
    assert tensors["tensorsolve(A, B).shape"] == (6,)
    assert all(v is True for v in tensors.values() if isinstance(v, bool))


def test_ex_functions_report_instead_of_raising():
    out = topic.experimental_functions(n=4, seed=0)
    assert "not positive-definite" in out["cholesky(batch with one bad matrix)"]
    info = out["cholesky_ex(batch).info"]
    assert info[0] == 0 and info[1] > 0 and info[2] == 0
    assert out["inv_ex(good).info"] == 0 and out["inv_ex(zeros).info"] > 0
    assert out["solve_ex(zeros, b).info"] > 0 and out["lu_factor_ex(zeros).info"] > 0
    assert out["the matrix is indefinite (eigenvalues of both signs)"] is True
    assert out["ldl_factor_ex(indefinite).info"] == 0 and out["ldl_solve residual"] < 1e-10
    experimental = {a.name for a in topic.TOPIC.apis if a.stability == "experimental"}
    assert "torch.linalg.cholesky_ex" in experimental and "torch.linalg.ldl_solve" in experimental


def test_batched_equals_loop():
    out = topic.batched(batch=7, n=3)
    assert out["equals the loop"] is True
    assert out["solve(A, B).shape for A (batch, n, n), B (batch, n, 2)"] == (7, 3, 2)
    assert out["solve((5, 1, n, n), (4, n, 2)).shape"] == (5, 4, 3, 2)
    assert out["det(A).shape"] == (7,)


def test_low_rank_error_matches_dropped_singular_values():
    errors = []
    for rank in (1, 4, 16, 64):
        out = topic.low_rank_image(rank=rank, size=64)
        assert out["relative error"] == pytest.approx(
            out["predicted from the dropped singular values"], abs=1e-10
        )
        assert torch.linalg.matrix_rank(out["approximation"]) <= rank
        errors.append(out["relative error"])
    assert errors == sorted(errors, reverse=True) and errors[-1] < 1e-10
    assert topic.low_rank_image(rank=8)["numbers stored / pixels"] < 1


def test_blas_products_match_plain_expressions():
    rows = topic.blas_products()
    assert len(rows) == 14
    assert all(row["matches the plain expression"] for row in rows)
    shapes = {row["call"]: row["result shape"] for row in rows}
    assert shapes["bmm(P, Q)"] == (5, 2, 4) and shapes["addbmm(M, P, Q)"] == (2, 4)


def test_lapack_and_lowrank():
    out = topic.lapack_and_lowrank(n=5, seed=0)
    assert all(v is True for v in out.values() if isinstance(v, bool))
    assert out["logdet(A)"] == pytest.approx(out["slogdet(A).logabsdet"])
    assert math.isnan(out["logdet(-A[:3, :3])"])
    assert out["svd_lowrank(M, q=5) shapes (U, S, V)"] == ((60, 5), (5,), (40, 5))
    assert out["lobpcg(A, k=1) eigenvalue"] == pytest.approx(out["eigvalsh(A).max()"], rel=1e-4)
    # pca_lowrank is approximate: close to the exact singular values of the centred data.
    assert torch.allclose(
        out["pca_lowrank(M, q=3) singular values"], out["svdvals(M - column means)[:3]"], rtol=0.2
    )


def test_trapezoid_converges_quadratically():
    out = topic.integration(points=11)
    assert out["trapezoid(sin(x), x)  (exact: 2)"] == pytest.approx(2.0, abs=0.02)
    assert out["trapezoid([1, 2, 3])"] == 4.0 and out["trapezoid([1, 2, 3], dx=0.5)"] == 2.0
    assert out["cumulative_trapezoid(sin(x), x)"].numel() == 10
    errors = list(out["error by number of points"].values())
    for coarse, fine in itertools.pairwise(errors):
        assert coarse / fine == pytest.approx(4.0, rel=0.05)
