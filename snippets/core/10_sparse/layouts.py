"""Five layouts of one matrix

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


if __name__ == "__main__":
    from pprint import pprint

    pprint(layouts())
