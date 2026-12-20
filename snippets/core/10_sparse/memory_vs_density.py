"""Memory against density

From torch-tour core/10, Sparse tensors. Runs on its own; needs torch.

Generated from src/torch_tour/core/t10_sparse.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator
from typing import Any

import torch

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


if __name__ == "__main__":
    from pprint import pprint

    pprint(memory_vs_density())
