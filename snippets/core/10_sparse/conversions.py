"""Converting between layouts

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


if __name__ == "__main__":
    from pprint import pprint

    pprint(conversions())
