"""Operations in torch.sparse

From torch-tour core/10, Sparse tensors. Runs on its own; needs torch.

Generated from src/torch_tour/core/t10_sparse.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator
from typing import Any

import torch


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(sparse_ops())
