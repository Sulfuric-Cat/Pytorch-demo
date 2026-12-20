"""Sparse gradients: nn.Embedding(sparse=True) and SparseAdam

From torch-tour core/10, Sparse tensors. Runs on its own; needs torch.

Generated from src/torch_tour/core/t10_sparse.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(sparse_gradients())
