"""core/10 · Sparse tensors.

When most entries of a matrix are zero (graph adjacency, bag-of-words counts,
embedding gradients), storing and multiplying the zeros wastes memory and
time. A sparse tensor stores only the specified elements plus index arrays
that say where they are. This topic draws those arrays for every layout,
measures when sparse storage pays off, and walks through the operations and
optimizers that understand it. The sparse API is in beta.

Docs: https://docs.pytorch.org/docs/2.15/sparse.html
"""

from __future__ import annotations

import contextlib
import time
import warnings
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

from torch_tour.env import Unavailable, pick_device, require
from torch_tour.registry import Api, Topic, demo

_BETA = {"stability": "beta"}
_PROTOTYPE = {"stability": "prototype"}

TOPIC = Topic(
    id="core/10",
    title="Sparse tensors",
    summary=(
        "COO, CSR, CSC, BSR and BSC storage drawn from one matrix, conversions, "
        "memory against density, the operations in torch.sparse, invariant checks, "
        "and sparse gradients with nn.Embedding and SparseAdam."
    ),
    apis=(
        # --- constructors ---
        Api("torch.sparse_coo_tensor", **_BETA),
        Api("torch.sparse_csr_tensor", **_BETA),
        Api("torch.sparse_csc_tensor", **_BETA),
        Api("torch.sparse_bsr_tensor", **_BETA),
        Api("torch.sparse_bsc_tensor", **_BETA),
        Api("torch.sparse_compressed_tensor", **_BETA),
        # --- conversions ---
        Api("torch.Tensor.to_sparse", **_BETA),
        Api("torch.Tensor.to_sparse_coo", **_BETA),
        Api("torch.Tensor.to_sparse_csr", **_BETA),
        Api("torch.Tensor.to_sparse_csc", **_BETA),
        Api("torch.Tensor.to_sparse_bsr", **_BETA),
        Api("torch.Tensor.to_sparse_bsc", **_BETA),
        Api("torch.Tensor.to_dense", **_BETA),
        # --- looking inside ---
        Api("torch.Tensor.indices", **_BETA),
        Api("torch.Tensor.values", **_BETA),
        Api("torch.Tensor.crow_indices", **_BETA),
        Api("torch.Tensor.col_indices", **_BETA),
        Api("torch.Tensor.ccol_indices", **_BETA),
        Api("torch.Tensor.row_indices", **_BETA),
        Api("torch.Tensor.sparse_dim", **_BETA),
        Api("torch.Tensor.dense_dim", **_BETA),
        Api("torch.Tensor.is_sparse", **_BETA),
        Api("torch.Tensor.is_sparse_csr", **_BETA),
        Api("torch.Tensor.coalesce", **_BETA),
        Api("torch.Tensor.is_coalesced", **_BETA),
        Api("torch.Tensor.sparse_mask", **_BETA),
        # --- operations ---
        Api("torch.sparse.mm", **_BETA),
        Api("torch.sparse.addmm", **_BETA),
        Api("torch.sparse.sum", **_BETA),
        Api("torch.sparse.softmax", **_BETA),
        Api("torch.sparse.log_softmax", **_BETA),
        Api("torch.sparse.spdiags", **_BETA),
        Api("torch.sparse.sampled_addmm", **_BETA),
        Api("torch.sparse.spsolve", **_BETA),
        Api("torch.smm", **_BETA),
        Api("torch.hspmm", **_BETA),
        Api("torch.sspaddmm", **_BETA),
        Api("torch.sparse.check_sparse_tensor_invariants", **_BETA),
        Api("torch.sparse.check_sparse_tensor_invariants.enable", **_BETA),
        Api("torch.sparse.check_sparse_tensor_invariants.disable", **_BETA),
        Api("torch.sparse.check_sparse_tensor_invariants.is_enabled", **_BETA),
        # --- sparse gradients ---
        Api("torch.nn.Embedding"),
        Api("torch.nn.EmbeddingBag"),
        Api("torch.optim.SparseAdam"),
        # --- 2:4 semi-structured sparsity (CUDA only) ---
        Api("torch.sparse.semi_structured.to_sparse_semi_structured", **_PROTOTYPE),
        Api("torch.sparse.SparseSemiStructuredTensor", **_PROTOTYPE),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/sparse.html",
        "https://docs.pytorch.org/docs/2.15/sparse.html#sparse-semi-structured-tensors",
        "https://docs.pytorch.org/docs/2.15/generated/torch.optim.SparseAdam.html",
    ),
)

_LAYOUTS = {
    "COO": torch.sparse_coo,
    "CSR": torch.sparse_csr,
    "CSC": torch.sparse_csc,
    "BSR": torch.sparse_bsr,
    "BSC": torch.sparse_bsc,
}


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    """Mute the one-time "Sparse CSR tensor support is in beta state" notice.

    PyTorch emits it once per process when the first compressed tensor is
    created; whichever demo ran first would otherwise print it.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
        yield


def _example() -> torch.Tensor:
    """A 4x6 matrix with six non-zeros, an empty row and an empty 2x2 block."""
    return torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0, 4.0, 0.0, 0.0],
            [0.0, 5.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )


def _parts(t: torch.Tensor) -> dict[str, torch.Tensor]:
    """The arrays a sparse tensor is made of, under the names of their accessors."""
    if t.layout == torch.sparse_coo:
        return {"indices()": t.indices(), "values()": t.values()}
    if t.layout in (torch.sparse_csr, torch.sparse_bsr):
        return {
            "crow_indices()": t.crow_indices(),
            "col_indices()": t.col_indices(),
            "values()": t.values(),
        }
    return {
        "ccol_indices()": t.ccol_indices(),
        "row_indices()": t.row_indices(),
        "values()": t.values(),
    }


def _nbytes(t: torch.Tensor) -> int:
    """Bytes held by a tensor: its elements, or its index and value arrays."""
    if t.layout == torch.strided:
        return t.nbytes
    return sum(part.nbytes for part in _parts(t).values())


@demo("Five layouts of one matrix")
def layouts(block: int = 2) -> dict[str, Any]:
    """Convert one small matrix to every sparse layout and expose the arrays inside.

    COO stores one (row, column) pair per element. CSR compresses the row
    numbers into pointers: row r owns the elements crow[r] .. crow[r+1]. CSC
    does the same by column. BSR and BSC store dense `block` x `block` tiles
    instead of single numbers, which suits matrices whose non-zeros cluster.
    """
    dense = _example()
    with _quiet():
        tensors = {
            "COO": dense.to_sparse(),
            "CSR": dense.to_sparse_csr(),
            "CSC": dense.to_sparse_csc(),
            # A block is stored if any of its elements is non-zero.
            "BSR": dense.to_sparse_bsr((block, block)),
            "BSC": dense.to_sparse_bsc((block, block)),
        }
    return {
        "dense": dense,
        "block": block,
        "layouts": {name: _parts(t) for name, t in tensors.items()},
        "facts": {
            name: {
                "layout": str(t.layout),
                # is_sparse is True for COO only; the compressed layouts have
                # their own flags (is_sparse_csr) or are told apart by .layout.
                "is_sparse": t.is_sparse,
                "is_sparse_csr": t.is_sparse_csr,
                "stored values": tuple(t.values().shape),
                "bytes": _nbytes(t),
            }
            for name, t in tensors.items()
        }
        | {"dense": {"layout": str(dense.layout), "bytes": _nbytes(dense)}},
    }


@demo("Building sparse tensors from their arrays")
def constructors() -> dict[str, Any]:
    """Call every constructor with hand-written index arrays for the same matrix.

    `check_invariants=True` validates the arrays (sorted, in range, consistent
    lengths). Without an explicit choice the constructors skip the checks and,
    in this release, warn once that they do.
    """
    dense = _example()
    values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    kw: dict[str, Any] = {"size": (4, 6), "check_invariants": True}
    # The four 2x2 blocks that contain a non-zero, block row by block row.
    blocks = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 0.0]],
            [[0.0, 2.0], [0.0, 0.0]],
            [[3.0, 0.0], [0.0, 5.0]],
            [[0.0, 4.0], [0.0, 0.0]],
        ]
    )
    with _quiet():
        built = {
            # One column of `indices` per element: (row, col).
            "sparse_coo_tensor(indices, values)": torch.sparse_coo_tensor(
                [[0, 0, 2, 2, 3], [2, 5, 0, 3, 1]], values, **kw
            ),
            # crow_indices has rows + 1 entries; row 1 is empty, so 2 repeats.
            "sparse_csr_tensor(crow, col, values)": torch.sparse_csr_tensor(
                [0, 2, 2, 4, 5], [2, 5, 0, 3, 1], values, **kw
            ),
            # Column-major order: values are listed column by column.
            "sparse_csc_tensor(ccol, row, values)": torch.sparse_csc_tensor(
                [0, 1, 2, 3, 4, 4, 5], [2, 3, 0, 2, 0], torch.tensor([3.0, 5, 1, 4, 2]), **kw
            ),
            # Indices count blocks, not elements: 2 block rows, 3 block columns.
            "sparse_bsr_tensor(crow, col, blocks)": torch.sparse_bsr_tensor(
                [0, 2, 4], [1, 2, 0, 1], blocks, **kw
            ),
            "sparse_bsc_tensor(ccol, row, blocks)": torch.sparse_bsc_tensor(
                [0, 1, 3, 4], [1, 0, 1, 0], blocks[[2, 0, 3, 1]], **kw
            ),
            # One constructor for all four compressed layouts.
            "sparse_compressed_tensor(..., layout=sparse_csr)": torch.sparse_compressed_tensor(
                [0, 2, 2, 4, 5], [2, 5, 0, 3, 1], values, layout=torch.sparse_csr, **kw
            ),
        }
        out: dict[str, Any] = {
            name: {
                "layout": str(t.layout),
                "equals the dense matrix": bool(torch.equal(t.to_dense(), dense)),
            }
            for name, t in built.items()
        }
        # The size can be left out; it is then the smallest that fits the indices.
        inferred = torch.sparse_coo_tensor([[0, 3], [2, 1]], [1.0, 5.0], check_invariants=True)
    out["size inferred from indices [[0, 3], [2, 1]]"] = tuple(inferred.shape)
    return out


@demo("Converting between layouts")
def conversions(block: int = 2) -> dict[str, Any]:
    """Which layout converts to which with `Tensor.to_sparse(layout=...)`."""
    dense = _example()
    names = list(_LAYOUTS)
    with _quiet():
        sources = {
            "COO": dense.to_sparse_coo(),
            "CSR": dense.to_sparse_csr(),
            "CSC": dense.to_sparse_csc(),
            "BSR": dense.to_sparse_bsr(block),
            "BSC": dense.to_sparse_bsc(block),
        }
        matrix = []
        for source in sources.values():
            row = []
            for target in names:
                # The block layouts need to know the block size.
                extra = {"blocksize": (block, block)} if target in ("BSR", "BSC") else {}
                try:
                    converted = source.to_sparse(layout=_LAYOUTS[target], **extra)
                    assert torch.equal(converted.to_dense(), dense)
                    row.append("ok")
                except RuntimeError:
                    # Block layouts cannot be unpacked to CSR/CSC directly;
                    # go through COO or dense instead.
                    row.append("not supported")
            matrix.append(row)
        via_coo = sources["BSR"].to_sparse_coo().to_sparse_csr()
        return {
            "names": names,
            "matrix": matrix,
            "facts": {
                "every layout .to_dense() equals the original": all(
                    torch.equal(s.to_dense(), dense) for s in sources.values()
                ),
                "dense.to_sparse() default layout": str(dense.to_sparse().layout),
                "BSR -> COO -> CSR works": bool(torch.equal(via_coo.to_dense(), dense)),
                # Transposing a CSR matrix is free: the same arrays read as CSC.
                "csr.t().layout": str(sources["CSR"].t().layout),
                # sparse_mask keeps the entries of a dense tensor at the
                # positions another sparse tensor specifies.
                "ones(4, 6).sparse_mask(coo).values()": torch.ones(4, 6)
                .sparse_mask(sources["COO"])
                .values(),
            },
        }


@demo("Hybrid and uncoalesced COO tensors")
def hybrid_and_uncoalesced() -> dict[str, Any]:
    """Two COO features the compressed layouts lack.

    A hybrid tensor is sparse in its first dimensions and dense in the rest:
    each index points at a whole dense slice (how embedding gradients are
    stored). An uncoalesced tensor may list an index more than once; the value
    is the sum, which makes appending updates cheap.
    """
    rows = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    # 1 sparse dimension (which row), 1 dense dimension (the row itself).
    # The constructor cannot know whether indices repeat, so the result counts
    # as uncoalesced unless is_coalesced=True vouches for unique, sorted indices.
    unvouched = torch.sparse_coo_tensor([[0, 2]], rows, (4, 2), check_invariants=True)
    hybrid = torch.sparse_coo_tensor(
        [[0, 2]], rows, (4, 2), check_invariants=True, is_coalesced=True
    )
    # Index (0, 1) appears twice.
    raw = torch.sparse_coo_tensor(
        [[0, 0, 1], [1, 1, 0]], [1.0, 2.0, 3.0], (2, 2), check_invariants=True
    )
    merged = raw.coalesce()
    out: dict[str, Any] = {
        "built without is_coalesced=True: is_coalesced()": unvouched.is_coalesced(),
        "built with is_coalesced=True: is_coalesced()": hybrid.is_coalesced(),
        "hybrid.sparse_dim(), hybrid.dense_dim()": (hybrid.sparse_dim(), hybrid.dense_dim()),
        "hybrid.indices()": hybrid.indices(),
        "hybrid.values()": hybrid.values(),
        "hybrid.to_dense()": hybrid.to_dense(),
        "raw.is_coalesced()": raw.is_coalesced(),
        "raw.to_dense()  (duplicates add up)": raw.to_dense(),
    }
    try:
        raw.indices()
    except RuntimeError as err:
        # indices() promises unique, sorted coordinates, which raw does not have.
        out["raw.indices()"] = "RuntimeError: " + str(err)
    out |= {
        "raw.coalesce().is_coalesced()": merged.is_coalesced(),
        "coalesced indices": merged.indices(),
        "coalesced values": merged.values(),
        # Adding sparse tensors may return an uncoalesced result.
        "(raw + raw).is_coalesced()": (raw + raw).is_coalesced(),
    }
    return out


@demo("Memory against density")
def memory_vs_density(n: int = 128, block: int = 4, seed: int = 0) -> dict[str, Any]:
    """Bytes used by each layout for an `n` x `n` float32 matrix as it fills up.

    Sparse storage pays for every element twice: the value and its indices
    (int64 by default). COO needs 4 + 2 * 8 = 20 bytes per element against 4
    dense bytes, so it only saves memory below 20% density; CSR needs about
    12 bytes and breaks even near 33%.
    """
    g = torch.Generator().manual_seed(seed)
    values = torch.rand(n, n, generator=g) + 0.1
    order = torch.rand(n, n, generator=g)
    densities = [0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.33, 0.5, 0.75, 1.0]
    series: dict[str, list[int]] = {name: [] for name in ("dense", *_LAYOUTS)}
    with _quiet():
        for density in densities:
            # Keep the same elements as the density grows, so curves are monotone.
            m = values * (order < density)
            series["dense"].append(_nbytes(m))
            series["COO"].append(_nbytes(m.to_sparse()))
            series["CSR"].append(_nbytes(m.to_sparse_csr()))
            series["CSC"].append(_nbytes(m.to_sparse_csc()))
            # Randomly placed non-zeros are the worst case for block layouts:
            # almost every stored block is mostly zeros.
            series["BSR"].append(_nbytes(m.to_sparse_bsr(block)))
            series["BSC"].append(_nbytes(m.to_sparse_bsc(block)))
    return {
        "density": densities,
        "bytes": series,
        "facts": {
            "dense bytes (n * n * 4)": n * n * 4,
            "COO bytes per stored element": 4 + 2 * 8,
            "CSR bytes per stored element (plus n + 1 row pointers)": 4 + 8,
            "COO break-even density": 4 / 20,
            "CSR break-even density (about)": round(4 / 12, 3),
        },
    }


@demo("Operations in torch.sparse")
def sparse_ops() -> dict[str, Any]:
    """The functions of `torch.sparse`, each on a small example, with the result layout."""
    dense = _example()
    v = torch.ones(6, 2)
    bias = torch.full((4, 2), 100.0)
    rows: list[dict[str, Any]] = []

    def record(call: str, result: torch.Tensor, why: str = "") -> None:
        rows.append(
            {
                "call": call,
                "result layout": str(result.layout).removeprefix("torch."),
                "result": result.to_dense(),
                "note": why,
            }
        )

    with _quiet():
        coo, csr = dense.to_sparse(), dense.to_sparse_csr()
        # sparse @ dense gives a dense result; sparse @ sparse stays sparse.
        record("torch.sparse.mm(coo, dense)", torch.sparse.mm(coo, v))
        record("torch.sparse.mm(csr, csr')", torch.sparse.mm(csr, dense.T.to_sparse_csr()))
        record("coo @ dense", coo @ v, "the @ operator dispatches on layout")
        record("torch.sparse.addmm(bias, coo, dense)", torch.sparse.addmm(bias, coo, v))
        # Reductions only visit the specified elements.
        record("torch.sparse.sum(coo)", torch.sparse.sum(coo))
        record("torch.sparse.sum(coo, dim=0)", torch.sparse.sum(coo, dim=0))
        # Unspecified elements count as -inf, not 0: they get probability 0
        # and each row's specified elements sum to 1. Dense softmax would
        # spread probability over all the zeros.
        record(
            "torch.sparse.softmax(coo, dim=1)",
            torch.sparse.softmax(coo, dim=1),
            "unspecified = -inf; an empty row stays empty",
        )
        record("torch.sparse.log_softmax(coo, dim=1)", torch.sparse.log_softmax(coo, dim=1))
        # Rows of the first argument are placed on the given diagonals.
        diagonals = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        record(
            "torch.sparse.spdiags(diagonals, offsets=[0, 1], (3, 3))",
            torch.sparse.spdiags(diagonals, torch.tensor([0, 1]), (3, 3)),
        )
        # alpha * (A @ B) evaluated only where csr has entries, plus beta * csr:
        # the building block of factorization models with sparse targets.
        record(
            "torch.sparse.sampled_addmm(csr, ones(4, 3), ones(3, 6))",
            torch.sparse.sampled_addmm(csr, torch.ones(4, 3), torch.ones(3, 6)),
            "3 where csr is specified, plus csr itself",
        )
        # Older COO-only products that pick the layout of the result.
        record("torch.smm(coo, dense)", torch.smm(coo, v), "sparse result")
        record("torch.hspmm(coo, dense)", torch.hspmm(coo, v), "hybrid sparse result")
        record(
            "torch.sspaddmm(sparse zeros, coo, dense)",
            torch.sspaddmm(torch.zeros(4, 2).to_sparse(), coo, v),
        )

        # A sparse direct solver. It exists only in builds with a sparse
        # solver backend (CUDA with cuDSS); elsewhere solve the dense system.
        system = (2 * torch.eye(3) + torch.diag(torch.ones(2), 1)).to_sparse_csr()
        rhs = torch.ones(3)
        try:
            solution, how = torch.sparse.spsolve(system, rhs), "torch.sparse.spsolve"
        except (NotImplementedError, RuntimeError):
            solution = torch.linalg.solve(system.to_dense(), rhs)
            how = "spsolve is not available in this build; used torch.linalg.solve on to_dense()"
    return {"rows": rows, "solve": {"x": solution, "computed with": how}}


@demo("Zero-preserving functions")
def zero_preserving_functions() -> list[dict[str, Any]]:
    """Which elementwise functions accept sparse input.

    A function with f(0) = 0 can be applied to the stored values alone and the
    result has the same sparsity pattern. A function with f(0) != 0 (cos, exp)
    would have to fill in every zero, so PyTorch refuses instead of silently
    producing a dense-sized result.
    """
    # fmt: off
    names = [
        # f(0) = 0
        "abs", "asin", "asinh", "atan", "atanh", "ceil", "conj_physical", "deg2rad",
        "erf", "erfinv", "expm1", "floor", "frac", "isinf", "isnan", "isneginf",
        "isposinf", "log1p", "neg", "rad2deg", "relu", "round", "sgn", "sign",
        "signbit", "sin", "sinh", "sqrt", "tan", "tanh", "trunc",
        # f(0) != 0
        "cos", "cosh", "exp", "sigmoid", "log", "reciprocal",
    ]
    # fmt: on
    dense = torch.tensor([[0.0, 0.5, 0.0], [-0.25, 0.0, 0.75]])
    rows = []
    with _quiet(), warnings.catch_warnings():
        # sqrt and friends legitimately produce NaN for the negative entry.
        warnings.simplefilter("ignore", RuntimeWarning)
        for name in names:
            fn = getattr(torch, name)
            row: dict[str, Any] = {"function": name, "f(0)": fn(torch.tensor(0.0)).item()}
            for label, sparse in (("COO", dense.to_sparse()), ("CSR", dense.to_sparse_csr())):
                try:
                    result = fn(sparse)
                    same = torch.allclose(
                        result.to_dense().float(), fn(dense).float(), equal_nan=True
                    )
                    row[label] = "ok" if same and result.layout == sparse.layout else "differs"
                except (NotImplementedError, RuntimeError):
                    row[label] = "not supported"
            rows.append(row)
    return rows


@demo("Checking sparse tensor invariants")
def invariants() -> dict[str, Any]:
    """Four ways to turn on validation of index arrays, and why to bother.

    Kernels trust the indices. An out-of-range index is therefore not an
    exception but an out-of-bounds memory access, so untrusted or hand-built
    index arrays should always be checked. The checks are off by default
    because they cost a pass over the indices.
    """
    checker = torch.sparse.check_sparse_tensor_invariants
    was_enabled = checker.is_enabled()
    # Index 5 does not fit into a size of 3. (The demo never reads this tensor.)
    bad_indices, bad_values = [[0, 5]], [1.0, 2.0]
    out: dict[str, Any] = {"checks enabled by default": was_enabled}

    def attempt(**kw: Any) -> str:
        try:
            torch.sparse_coo_tensor(bad_indices, bad_values, (3,), **kw)
            return "built without complaint"
        except RuntimeError as err:
            return "RuntimeError: " + str(err)

    try:
        out["check_invariants=False"] = attempt(check_invariants=False)
        # 1. Per call.
        out["check_invariants=True"] = attempt(check_invariants=True)
        # 2. For a block of code (also usable as a function decorator).
        with checker():
            out["inside `with check_sparse_tensor_invariants():`"] = attempt()
            out["is_enabled() inside the block"] = checker.is_enabled()
        out["is_enabled() after the block"] = checker.is_enabled()
        # 3. Process-wide, e.g. while debugging.
        checker.enable()
        out["after enable()"] = attempt()
        with _quiet():
            try:
                # The compressed layouts have their own rules, e.g. the last
                # row pointer must equal the number of stored elements.
                torch.sparse_csr_tensor([0, 1, 3], [0, 1], [1.0, 2.0])
            except RuntimeError as err:
                out["sparse_csr_tensor([0, 1, 3], [0, 1], [1, 2])"] = "RuntimeError: " + str(err)
    finally:
        # Global switch: put it back the way it was found.
        if was_enabled:
            checker.enable()
        else:
            checker.disable()
    out["restored to"] = checker.is_enabled()
    return out


@demo(
    "Sparse against dense matrix multiplication: timing",
    slow=True,
    fast={"n": 300, "columns": 8, "repeats": 2},
)
def matmul_timing(n: int = 1500, columns: int = 32, repeats: int = 5, seed: int = 0) -> dict:
    """Time `A @ X` for an `n` x `n` matrix A stored dense, as COO and as CSR.

    Dense kernels are heavily vectorized, so sparse only wins when A is very
    sparse; where the crossover lies depends on the machine. The numbers are a
    measurement on this machine at this moment, nothing more.
    """
    device = pick_device()
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, columns, generator=g).to(device)
    densities = [0.001, 0.01, 0.05, 0.2]
    times: dict[str, list[float]] = {"dense": [], "COO": [], "CSR": []}

    def best_of(matrix: torch.Tensor) -> float:
        matrix @ x  # warm-up: the first call pays for lazy initialization
        best = float("inf")
        for _ in range(repeats):
            start = time.perf_counter()
            matrix @ x
            if device.type != "cpu":
                # Accelerators return before the work is done.
                torch.accelerator.synchronize()
            best = min(best, time.perf_counter() - start)
        # The minimum is the least disturbed run on a shared machine.
        return best * 1e3

    with _quiet():
        for density in densities:
            mask = torch.rand(n, n, generator=g) < density
            a = (torch.randn(n, n, generator=g) * mask).to(device)
            times["dense"].append(best_of(a))
            times["COO"].append(best_of(a.to_sparse()))
            try:
                times["CSR"].append(best_of(a.to_sparse_csr()))
            except (NotImplementedError, RuntimeError):
                # Not every accelerator backend implements CSR.
                times["CSR"].append(float("nan"))
    return {"density": densities, "milliseconds": times, "device": str(device), "n": n}


@demo("Sparse gradients: nn.Embedding(sparse=True) and SparseAdam")
def sparse_gradients(vocab: int = 1000, dim: int = 32, batch: int = 8) -> dict[str, Any]:
    """Gradient and optimizer step of an embedding table when few rows are used.

    A batch touches `batch` rows out of `vocab`. The dense gradient is a
    `vocab` x `dim` matrix of almost only zeros; with `sparse=True` autograd
    returns a hybrid COO tensor holding just the touched rows, and SparseAdam
    updates just those rows and their moment estimates.
    """
    g = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, vocab, (batch,), generator=g)
    tokens[1] = tokens[0]  # a repeated token, to show an uncoalesced gradient

    dense_table = nn.Embedding(vocab, dim)
    dense_table(tokens).sum().backward()

    table = nn.Embedding(vocab, dim, sparse=True)
    table(tokens).sum().backward()
    grad = table.weight.grad

    out: dict[str, Any] = {
        "dense gradient: layout, bytes": (
            str(dense_table.weight.grad.layout),
            _nbytes(dense_table.weight.grad),
        ),
        "sparse gradient: layout, bytes": (str(grad.layout), _nbytes(grad.coalesce())),
        "sparse_dim(), dense_dim()": (grad.sparse_dim(), grad.dense_dim()),
        # One entry per lookup: the repeated token is listed twice.
        "is_coalesced()": grad.is_coalesced(),
        "rows in the gradient after coalesce()": grad.coalesce().indices().numel(),
        "distinct tokens in the batch": tokens.unique().numel(),
        "same numbers as the dense gradient": bool(
            torch.equal(grad.to_dense(), dense_table.weight.grad)
        ),
    }

    before = table.weight.detach().clone()
    torch.optim.SparseAdam(table.parameters(), lr=0.1).step()
    changed = (table.weight.detach() != before).any(dim=1)
    out["rows changed by SparseAdam.step()"] = int(changed.sum())
    out["they are exactly the batch's tokens"] = bool(
        torch.equal(changed.nonzero().flatten(), tokens.unique())
    )
    try:
        torch.optim.Adam(table.parameters()).step()
    except RuntimeError as err:
        out["Adam.step() on a sparse gradient"] = "RuntimeError: " + str(err)
    try:
        # Weight decay adds lr * decay * weight for every row, which is dense.
        torch.optim.SGD(table.parameters(), lr=0.1, weight_decay=0.01).step()
    except RuntimeError as err:
        out["SGD(weight_decay=0.01).step()"] = "RuntimeError: " + str(err)
    torch.optim.SGD(table.parameters(), lr=0.1).step()
    out["plain SGD.step()"] = "ok"

    bag = nn.EmbeddingBag(vocab, dim, sparse=True)
    bag(tokens.reshape(2, -1)).sum().backward()
    out["nn.EmbeddingBag(sparse=True) gradient layout"] = str(bag.weight.grad.layout)
    return out


@demo("Semi-structured (2:4) sparsity", requires=("cuda",))
def semi_structured(rows: int = 128, cols: int = 128) -> dict[str, Any]:
    """Compress a matrix with two zeros in every group of four and multiply with it.

    2:4 sparsity is a pattern NVIDIA GPUs accelerate through cuSPARSELt: the
    kept half of the values is stored with 2 bits of position per value, and
    `torch.mm` runs on the compressed form. Prototype, CUDA only; float16
    sizes must be multiples of 64.
    """
    require("cuda")
    device = torch.device("cuda")
    # The pattern [0, 0, 1, 1] repeated: exactly 2 of every 4 elements are zero.
    a = torch.tensor([0.0, 0.0, 1.0, 1.0]).tile((rows, cols // 4)).half().to(device)
    b = torch.rand(cols, 64, device=device).half()
    try:
        a_sparse = torch.sparse.to_sparse_semi_structured(a)
    except RuntimeError as err:
        raise Unavailable(
            "This CUDA build cannot create semi-structured tensors: " + str(err).split("\n")[0],
            "It needs a GPU and a torch build with cuSPARSELt.",
        ) from err
    product = torch.mm(a_sparse, b)
    return {
        "type": type(a_sparse).__name__,
        "is a SparseSemiStructuredTensor": isinstance(
            a_sparse, torch.sparse.SparseSemiStructuredTensor
        ),
        "shape": tuple(a_sparse.shape),
        # Half of the elements, in the dense dtype.
        "values().shape": tuple(a_sparse.values().shape),
        # The position metadata, 2 bits per kept value packed into int16.
        "indices().dtype": str(a_sparse.indices().dtype),
        "mm(sparse, dense) matches mm(dense, dense)": bool(torch.allclose(product, torch.mm(a, b))),
        "to_dense() round trip": bool(torch.equal(a_sparse.to_dense(), a)),
        # 1/2 for the values plus 2 of 16 bits for the positions = 9/16.
        "compression factor for float16 (from the docs)": 9 / 16,
    }
