"""Hybrid and uncoalesced COO tensors

From torch-tour core/10, Sparse tensors. Runs on its own; needs torch.

Generated from src/torch_tour/core/t10_sparse.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(hybrid_and_uncoalesced())
