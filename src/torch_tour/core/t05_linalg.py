"""core/05 · Linear algebra.

`torch.linalg` is NumPy's and SciPy's linear algebra on tensors: batched,
differentiable and on any device. This topic shows what each decomposition
looks like, which solver fits which matrix, and why "the answer is wrong" is so
often a statement about the condition number rather than about the code.

Docs: https://docs.pytorch.org/docs/stable/linalg.html
      https://docs.pytorch.org/docs/stable/torch.html#blas-and-lapack-operations
"""

from __future__ import annotations

import math
from typing import Any

import torch

from torch_tour.registry import Api, Topic, demo

_LINALG = (
    "norm vector_norm matrix_norm diagonal det slogdet cond matrix_rank "
    "cholesky qr lu lu_factor eig eigvals eigh eigvalsh svd svdvals "
    "solve solve_triangular lu_solve lstsq inv pinv "
    "matrix_exp matrix_power matrix_sqrth cross matmul vecdot multi_dot householder_product "
    "tensorinv tensorsolve vander LinAlgError"
)
# The docs list these under "Experimental Functions" (or say so in the docstring).
_EXPERIMENTAL = "cholesky_ex inv_ex solve_ex lu_factor_ex ldl_factor ldl_factor_ex ldl_solve polar"
_BLAS_LAPACK = (
    "matmul mm bmm mv dot vdot inner outer addmm addmv addbmm baddbmm addr "
    "cholesky_solve cholesky_inverse geqrf ormqr orgqr lu_unpack det slogdet logdet inverse "
    "pinverse matrix_exp matrix_power svd_lowrank pca_lowrank lobpcg "
    "trapezoid trapz cumulative_trapezoid"
)

TOPIC = Topic(
    id="core/05",
    title="Linear algebra",
    summary=(
        "Norms and matrix properties, every decomposition as a picture of its factors, "
        "solvers and conditioning, inverses, matrix functions, batched linear algebra, "
        "low-rank approximation, and the BLAS/LAPACK functions of the torch namespace."
    ),
    apis=(
        *(Api(f"torch.linalg.{name}") for name in _LINALG.split()),
        *(Api(f"torch.linalg.{name}", stability="experimental") for name in _EXPERIMENTAL.split()),
        *(Api(f"torch.{name}") for name in _BLAS_LAPACK.split()),
    ),
    docs=(
        "https://docs.pytorch.org/docs/stable/linalg.html",
        "https://docs.pytorch.org/docs/stable/torch.html#blas-and-lapack-operations",
        "https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html",
    ),
)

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


@demo("Matrix properties")
def matrix_properties(n: int = 4, seed: int = 0) -> dict[str, Any]:
    """Numbers that summarise a square matrix: determinant, rank, condition number.

    The matrix is random, then its last row is replaced by the sum of the first
    two in a second copy, to show what the same functions say about a singular matrix.
    """
    a = _random(n, seed)
    singular = a.clone()
    singular[-1] = a[0] + a[1]
    sign, logabsdet = LA.slogdet(a)
    return {
        "det(A)": LA.det(a).item(),
        # slogdet returns sign and log|det| separately. The determinant of a
        # large matrix overflows or underflows long before its logarithm does.
        "slogdet(A)": (sign.item(), round(logabsdet.item(), 6)),
        "sign * exp(logabsdet)": (sign * logabsdet.exp()).item(),
        "det(A @ A) == det(A) ** 2": math.isclose(
            LA.det(a @ a).item(), LA.det(a).item() ** 2, rel_tol=1e-9
        ),
        # The rank counts singular values above a tolerance, not exact zeros.
        "matrix_rank(A)": LA.matrix_rank(a).item(),
        "matrix_rank(singular)": LA.matrix_rank(singular).item(),
        "det(singular)": LA.det(singular).item(),
        # cond is the ratio of the largest to the smallest singular value: how
        # much a relative error in b can grow in the solution of A x = b.
        "cond(A)": LA.cond(a).item(),
        "svdvals(A).max() / svdvals(A).min()": (LA.svdvals(a).max() / LA.svdvals(a).min()).item(),
        "cond(singular)": LA.cond(singular).item(),
        # linalg.diagonal reads the diagonal of the *last two* dimensions,
        # which is what a batch of matrices needs; torch.diagonal defaults to the first two.
        "linalg.diagonal(zeros(2, 3, 3)).shape": tuple(LA.diagonal(torch.zeros(2, 3, 3)).shape),
        "torch.diagonal(zeros(2, 3, 3)).shape": tuple(torch.diagonal(torch.zeros(2, 3, 3)).shape),
        "sum of eigenvalues == trace": math.isclose(
            LA.eigvals(a).sum().real.item(), LA.diagonal(a).sum().item(), rel_tol=1e-9
        ),
    }


@demo("Vector and matrix norms")
def norms(points: int = 200) -> dict[str, Any]:
    """`vector_norm`, `matrix_norm` and the `norm` that picks between them.

    Prefer the two explicit functions: `norm` treats a 2-D input as a vector for
    the default order but as a matrix once `ord` is given, which is easy to misread.
    """
    v = torch.tensor([3.0, -4.0, 0.0])
    m = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    vector = {
        "ord=2 (default)": LA.vector_norm(v).item(),
        "ord=1": LA.vector_norm(v, ord=1).item(),
        "ord=inf": LA.vector_norm(v, ord=torch.inf).item(),
        "ord=-inf": LA.vector_norm(v, ord=-torch.inf).item(),
        # ord=0 counts the nonzero entries. It is not a norm, but it is what
        # "sparsity" means.
        "ord=0": LA.vector_norm(v, ord=0).item(),
        "ord=3": round(LA.vector_norm(v, ord=3).item(), 4),
    }
    matrix = {
        # Frobenius: the 2-norm of the entries, as if the matrix were a vector.
        "ord='fro' (default)": round(LA.matrix_norm(m).item(), 4),
        # Nuclear: the sum of the singular values.
        "ord='nuc'": round(LA.matrix_norm(m, ord="nuc").item(), 4),
        # Spectral: the largest singular value, the most the matrix can stretch a vector.
        "ord=2": round(LA.matrix_norm(m, ord=2).item(), 4),
        "ord=-2": round(LA.matrix_norm(m, ord=-2).item(), 4),
        # 1 and inf are the largest absolute column sum and row sum.
        "ord=1": LA.matrix_norm(m, ord=1).item(),
        "ord=inf": LA.matrix_norm(m, ord=torch.inf).item(),
    }
    dispatch = {
        "norm(m) == matrix_norm(m, 'fro')": bool(LA.norm(m) == LA.matrix_norm(m)),
        "norm(m, ord=2) == matrix_norm(m, 2)": bool(LA.norm(m, ord=2) == LA.matrix_norm(m, ord=2)),
        # vector_norm flattens whatever it gets unless told a dim.
        "vector_norm(m, ord=2) == Frobenius": bool(
            torch.isclose(LA.vector_norm(m, ord=2), LA.matrix_norm(m))
        ),
        "vector_norm(m, dim=1)": LA.vector_norm(m, dim=1).tolist(),
    }
    # The unit "circle" of each p-norm: scale directions so that their norm is 1.
    angle = torch.linspace(0, 2 * torch.pi, points)
    direction = torch.stack([angle.cos(), angle.sin()], dim=1)
    balls = {}
    for p in (0.5, 1.0, 2.0, 4.0, torch.inf):
        unit = direction / LA.vector_norm(direction, ord=p, dim=1, keepdim=True)
        balls[f"p = {p:g}"] = (unit[:, 0], unit[:, 1])
    return {"vector_norm": vector, "matrix_norm": matrix, "norm": dispatch, "unit balls": balls}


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


@demo("Decompositions as factors")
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


@demo("Spectra: eigenvalues and singular values")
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


@demo("Solving linear systems")
def solvers(n: int = 6, seed: int = 0) -> list[dict[str, Any]]:
    """Seven ways to solve A X = B for a symmetric positive-definite A.

    All agree here. They differ in what they assume about A, in cost, and in
    whether the factorization can be reused for another right-hand side.
    """
    a = _spd(n, seed)
    b = _random(2, seed + 1, m=n)  # two right-hand sides at once

    lu, pivots = LA.lu_factor(a)
    chol = LA.cholesky(a)
    q, r = LA.qr(a)
    methods = {
        # The default choice: LU with partial pivoting, nothing assumed about A.
        "solve(A, B)": LA.solve(a, b),
        # The same LU, kept: every further right-hand side costs only two
        # triangular solves.
        "lu_factor(A), then lu_solve(LU, pivots, B)": LA.lu_solve(lu, pivots, b),
        # For SPD matrices Cholesky is about twice as fast as LU and cannot
        # suffer from bad pivots.
        "cholesky(A), then cholesky_solve(B, L)": torch.cholesky_solve(b, chol),
        # What cholesky_solve does inside: forward then backward substitution.
        "two solve_triangular calls with L": LA.solve_triangular(
            chol.mT, LA.solve_triangular(chol, b, upper=False), upper=True
        ),
        # QR is slower but more stable for ill-conditioned A: R X = Qᵀ B.
        "qr(A), then solve_triangular(R, Qᵀ B)": LA.solve_triangular(r, q.mT @ b, upper=True),
        # lstsq also handles non-square and rank-deficient A.
        "lstsq(A, B).solution": LA.lstsq(a, b).solution,
        # Never needed for solving: slower and less accurate than solve.
        "inv(A) @ B": LA.inv(a) @ b,
    }
    rows = [
        {
            "method": name,
            "solution shape": tuple(x.shape),
            "residual |A X - B| / |B|": (LA.matrix_norm(a @ x - b) / LA.matrix_norm(b)).item(),
        }
        for name, x in methods.items()
    ]
    # left=False solves X A = B instead, without transposing by hand.
    x_right = LA.solve(a, b.mT, left=False)
    rows.append(
        {
            "method": "solve(A, Bᵀ, left=False)  solves X A = Bᵀ",
            "solution shape": tuple(x_right.shape),
            "residual |A X - B| / |B|": (
                LA.matrix_norm(x_right @ a - b.mT) / LA.matrix_norm(b)
            ).item(),
        }
    )
    return rows


@demo("Least squares: fitting a polynomial")
def least_squares(
    points: int = 30, degree: int = 3, noise: float = 0.2, seed: int = 0
) -> dict[str, Any]:
    """Fit a polynomial to noisy samples with `lstsq` on a Vandermonde matrix.

    With more equations than unknowns there is no exact solution; least squares
    finds the coefficients with the smallest squared residual.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.linspace(-1, 1, points, dtype=torch.float64)
    truth = torch.sin(3 * x)
    y = truth + noise * torch.randn(points, dtype=torch.float64, generator=g)

    # linalg.vander puts 1, x, x², ... in the columns (increasing powers,
    # unlike torch.vander): one column per coefficient.
    design = LA.vander(x, N=degree + 1)
    fit = LA.lstsq(design, y.unsqueeze(1))
    coefficients = fit.solution.squeeze(1)

    # The same answer from the pseudo-inverse, and from the normal equations.
    # The normal equations square the condition number, so they lose twice as
    # many digits; lstsq works on the design matrix itself.
    via_pinv = LA.pinv(design) @ y
    via_normal = LA.solve(design.mT @ design, design.mT @ y)

    dense = torch.linspace(-1, 1, 200, dtype=torch.float64)
    return {
        "x": x,
        "y": y,
        "dense x": dense,
        "fit": LA.vander(dense, N=degree + 1) @ coefficients,
        "truth": torch.sin(3 * dense),
        "coefficients (constant first)": coefficients,
        "design matrix shape": tuple(design.shape),
        "rank reported by lstsq": fit.rank.item(),
        "rms residual": (design @ coefficients - y).square().mean().sqrt().item(),
        "pinv(X) @ y agrees": bool(torch.allclose(via_pinv, coefficients, atol=1e-6)),
        "normal equations agree": bool(torch.allclose(via_normal, coefficients, atol=1e-6)),
        "cond(X)": LA.cond(design).item(),
        "cond(XᵀX)": LA.cond(design.mT @ design).item(),
    }


@demo("Conditioning: how much accuracy a solve can lose")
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


@demo("Inverses and pseudo-inverses")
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


@demo("Matrix functions: exp, power, square root")
def matrix_functions(degrees: float = 90.0, power: int = 3, frames: int = 6) -> dict[str, Any]:
    """Functions of a whole matrix, which are not the elementwise functions.

    `matrix_exp` sums the power series I + A + A²/2! + ... It turns a generator
    of motion into the motion: the exponential of a skew-symmetric matrix is a rotation.
    """
    theta = math.radians(degrees)
    generator = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)
    rotation = LA.matrix_exp(theta * generator)
    expected = torch.tensor(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=torch.float64,
    )
    # An arrow-like outline, rotated in equal steps up to theta: one matrix_exp
    # call on a batch of matrices.
    shape = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 0.3], [0.3, 0.3], [0.3, 1.0], [0.0, 1.0], [0.0, 0.0]],
        dtype=torch.float64,
    )
    fractions = torch.linspace(0, 1, frames, dtype=torch.float64)
    rotations = LA.matrix_exp(fractions.reshape(-1, 1, 1) * theta * generator)
    outlines = shape @ rotations.mT  # (frames, points, 2)

    a = torch.tensor([[2.0, 1.0], [1.0, 3.0]], dtype=torch.float64)  # symmetric positive-definite
    b = torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
    root = LA.matrix_sqrth(a)
    return {
        "matrix_exp(theta * G)": rotation,
        "is the rotation by theta": bool(torch.allclose(rotation, expected, atol=1e-12)),
        "torch.exp(theta * G)  (elementwise, not the same)": torch.exp(theta * generator),
        "outlines": {
            f"{float(f) * degrees:.0f}°": (outlines[i, :, 0], outlines[i, :, 1])
            for i, f in enumerate(fractions)
        },
        # exp(A + B) = exp(A) exp(B) only holds when A and B commute.
        "exp(A + B) == exp(A) exp(B) for non-commuting A, B": bool(
            torch.allclose(LA.matrix_exp(a + b), LA.matrix_exp(a) @ LA.matrix_exp(b))
        ),
        "exp(A + A) == exp(A) exp(A)": bool(
            torch.allclose(LA.matrix_exp(a + a), LA.matrix_exp(a) @ LA.matrix_exp(a))
        ),
        # matrix_power uses repeated squaring; negative powers invert first.
        f"matrix_power(A, {power})": LA.matrix_power(a, power),
        "equals A @ A @ ... @ A": bool(
            torch.allclose(LA.matrix_power(a, power), LA.multi_dot([a] * power) if power > 1 else a)
        ),
        "matrix_power(A, 0)": LA.matrix_power(a, 0),
        # matrix_sqrth: the symmetric positive-definite X with X X = A.
        "matrix_sqrth(A)": root,
        "X @ X == A": bool(torch.allclose(root @ root, a, atol=1e-12)),
        # The elementwise square root is a different thing altogether.
        "torch.sqrt(A) @ torch.sqrt(A) == A": bool(torch.allclose(a.sqrt() @ a.sqrt(), a)),
        "torch.matrix_exp / torch.matrix_power are the same functions": bool(
            torch.equal(torch.matrix_exp(a), LA.matrix_exp(a))
            and torch.equal(torch.matrix_power(a, 2), LA.matrix_power(a, 2))
        ),
    }


@demo("Products")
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


@demo("Tensor inverses: tensorinv and tensorsolve")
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


@demo("Experimental: the *_ex functions and LDL")
def experimental_functions(n: int = 4, seed: int = 0) -> dict[str, Any]:
    """Variants that report failure through an `info` tensor instead of raising.

    In a batch of a thousand matrices one singular member should not abort the
    other 999. The `_ex` functions return LAPACK's status per matrix (0 means
    success) and leave the decision to you. The docs mark them experimental.
    """
    good = _spd(n, seed)
    bad = -good  # negative definite: Cholesky must fail
    singular = torch.zeros(n, n, dtype=torch.float64)
    batch = torch.stack([good, bad, good])
    rhs = torch.ones(n, dtype=torch.float64)

    try:
        LA.cholesky(batch)
        raised = "no error"
    except LA.LinAlgError as err:
        raised = str(err)

    # LDL factors symmetric *indefinite* matrices, where Cholesky does not exist.
    indefinite = _random(n, seed)
    indefinite = indefinite + indefinite.mT
    ld, pivots = LA.ldl_factor(indefinite)
    x = LA.ldl_solve(ld, pivots, rhs.unsqueeze(1))
    return {
        "cholesky(batch with one bad matrix)": raised,
        # info > 0 names the leading minor that is not positive-definite.
        "cholesky_ex(batch).info": LA.cholesky_ex(batch).info.tolist(),
        "inv_ex(good).info": LA.inv_ex(good).info.item(),
        "inv_ex(zeros).info": LA.inv_ex(singular).info.item(),
        "solve_ex(good, b).info": LA.solve_ex(good, rhs).info.item(),
        "solve_ex(zeros, b).info": LA.solve_ex(singular, rhs).info.item(),
        "lu_factor_ex(zeros).info": LA.lu_factor_ex(singular).info.item(),
        # check_errors=True turns a nonzero info back into an exception.
        "cholesky_ex(good, check_errors=True).info": LA.cholesky_ex(
            good, check_errors=True
        ).info.item(),
        "the matrix is indefinite (eigenvalues of both signs)": bool(
            LA.eigvalsh(indefinite).min() < 0 < LA.eigvalsh(indefinite).max()
        ),
        "ldl_factor(indefinite).LD.shape": tuple(ld.shape),
        "ldl_factor pivots": pivots.tolist(),
        "ldl_factor_ex(indefinite).info": LA.ldl_factor_ex(indefinite).info.item(),
        "ldl_solve residual": (
            LA.vector_norm(indefinite @ x.squeeze(1) - rhs) / LA.vector_norm(rhs)
        ).item(),
    }


@demo("Batched linear algebra")
def batched(batch: int = 64, n: int = 3, seed: int = 0) -> dict[str, Any]:
    """Every `linalg` function treats leading dimensions as a batch of matrices.

    One call replaces a Python loop, and on an accelerator one kernel launch
    replaces thousands.
    """
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(batch, n, n, dtype=torch.float64, generator=g)
    b = torch.randn(batch, n, 2, dtype=torch.float64, generator=g)

    at_once = LA.solve(a, b)
    one_by_one = torch.stack([LA.solve(a[i], b[i]) for i in range(batch)])
    grid = torch.randn(5, 1, n, n, dtype=torch.float64, generator=g)
    many = torch.randn(4, n, 2, dtype=torch.float64, generator=g)
    return {
        "solve(A, B).shape for A (batch, n, n), B (batch, n, 2)": tuple(at_once.shape),
        "equals the loop": bool(torch.allclose(at_once, one_by_one, atol=1e-9)),
        "det(A).shape": tuple(LA.det(a).shape),
        "inv(A).shape": tuple(LA.inv(a).shape),
        "svdvals(A).shape": tuple(LA.svdvals(a).shape),
        "eigvals(A).shape": tuple(LA.eigvals(a).shape),
        "qr(A).Q.shape": tuple(LA.qr(a).Q.shape),
        "matrix_norm(A).shape": tuple(LA.matrix_norm(a).shape),
        # Batch dimensions broadcast like any others: 5 matrices against 4
        # right-hand sides gives all 20 solutions.
        "solve((5, 1, n, n), (4, n, 2)).shape": tuple(LA.solve(grid, many).shape),
        # A 2-D B with a batched A is read as a batch of vectors when it can be.
        "solve((batch, n, n), (batch, n)).shape": tuple(LA.solve(a, b[..., 0]).shape),
        # mT transposes the last two dims and so is the batch-safe transpose.
        "A.mT.shape": tuple(a.mT.shape),
    }


def _test_image(size: int) -> torch.Tensor:
    """A synthetic image whose parts need very different ranks."""
    axis = torch.linspace(-1, 1, size, dtype=torch.float64)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    # A smooth separable wave: exactly rank 1.
    image = 0.3 * torch.sin(3 * x) * torch.cos(2 * y)
    # An axis-aligned rectangle: also rank 1.
    image += 0.8 * ((x.abs() < 0.25) & (y > 0.2) & (y < 0.8))
    # A disc: its curved edge needs many rank-1 terms.
    image += 0.9 * (((x + 0.45) ** 2 + (y + 0.4) ** 2) < 0.12)
    # A diagonal stripe: the worst case for a row-times-column expansion.
    image += 0.7 * ((x - y - 0.9).abs() < 0.08)
    return image


@demo("Low-rank approximation of an image")
def low_rank_image(rank: int = 8, size: int = 64) -> dict[str, Any]:
    """Keep the `rank` largest singular values of an image and drop the rest.

    The truncated SVD is the best approximation of that rank in the Frobenius
    norm (Eckart-Young), and its error is exactly the energy of the discarded
    singular values.
    """
    image = _test_image(size)
    u, s, vh = LA.svd(image, full_matrices=False)
    k = max(1, min(rank, size))
    # Scale the kept columns of U by their singular values, then recombine.
    approximation = (u[:, :k] * s[:k]) @ vh[:k]
    error = (LA.matrix_norm(image - approximation) / LA.matrix_norm(image)).item()
    return {
        "image": image,
        "approximation": approximation,
        "difference": image - approximation,
        "singular values": s,
        "rank": k,
        "relative error": error,
        "predicted from the dropped singular values": (
            s[k:].square().sum().sqrt() / s.square().sum().sqrt()
        ).item(),
        # Storing U_k, s_k and V_k instead of the pixels.
        "numbers stored / pixels": k * (2 * size + 1) / size**2,
        "numerical rank of the image": LA.matrix_rank(image).item(),
    }


@demo("BLAS products of the torch namespace")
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


@demo("LAPACK helpers and randomized low-rank methods")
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


@demo("Numerical integration: trapezoid")
def integration(points: int = 11) -> dict[str, Any]:
    """Integrate sampled values with the trapezoid rule, in one go or cumulatively.

    The docs list these with the BLAS/LAPACK operations. The error of the rule
    shrinks with the square of the spacing.
    """
    x = torch.linspace(0, torch.pi, points, dtype=torch.float64)
    y = torch.sin(x)
    total = torch.trapezoid(y, x=x)
    # Uneven sample positions are fine when x is given.
    uneven = torch.tensor([0.0, 0.1, 0.5, 2.0, torch.pi], dtype=torch.float64)
    errors = {}
    for n in (5, 9, 17, 33, 65):
        grid = torch.linspace(0, torch.pi, n, dtype=torch.float64)
        errors[n] = abs(torch.trapezoid(torch.sin(grid), x=grid).item() - 2.0)
    return {
        "x": x,
        "sin(x)": y,
        # One element shorter than the input: the integral up to each sample after the first.
        "cumulative_trapezoid(sin(x), x)": torch.cumulative_trapezoid(y, x=x),
        "exact running integral 1 - cos(x)": 1 - torch.cos(x),
        "trapezoid(sin(x), x)  (exact: 2)": total.item(),
        # Without x the samples are taken to be dx apart (1 by default).
        "trapezoid([1, 2, 3])": torch.trapezoid(torch.tensor([1.0, 2.0, 3.0])).item(),
        "trapezoid([1, 2, 3], dx=0.5)": torch.trapezoid(
            torch.tensor([1.0, 2.0, 3.0]), dx=0.5
        ).item(),
        "trapz is the same function": bool(torch.equal(torch.trapz(y, x=x), total)),
        "on uneven samples": torch.trapezoid(torch.sin(uneven), x=uneven).item(),
        "error by number of points": errors,
    }
