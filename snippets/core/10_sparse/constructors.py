"""Building sparse tensors from their arrays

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


if __name__ == "__main__":
    from pprint import pprint

    pprint(constructors())
