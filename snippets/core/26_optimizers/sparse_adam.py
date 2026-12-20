"""SparseAdam and sparse embedding gradients

From torch-tour core/26, Optimizers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t26_optimizers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def sparse_adam(vocabulary: int = 12, dim: int = 4) -> dict[str, Any]:
    """Update only the embedding rows that a batch used.

    `nn.Embedding(sparse=True)` produces a sparse gradient that lists just the
    looked-up rows. SparseAdam updates those rows and their moments and leaves
    everything else alone. Dense Adam keeps moving every row it has ever seen,
    because the momentum of old gradients decays slowly: correct, but it costs a
    full pass over the table at every step.
    """
    torch.manual_seed(0)
    sparse_table = nn.Embedding(vocabulary, dim, sparse=True)
    dense_table = nn.Embedding(vocabulary, dim)
    dense_table.load_state_dict(sparse_table.state_dict())
    optimizers = {
        "SparseAdam": (sparse_table, torch.optim.SparseAdam(sparse_table.parameters(), lr=0.1)),
        "Adam": (dense_table, torch.optim.Adam(dense_table.parameters(), lr=0.1)),
    }
    batches = [torch.tensor([1, 3, 3, 7]), torch.tensor([2])]
    out: dict[str, Any] = {"batch 1 uses rows": [1, 3, 7], "batch 2 uses rows": [2]}
    moved: dict[str, torch.Tensor] = {}
    for name, (table, optimizer) in optimizers.items():
        for index, batch in enumerate(batches, start=1):
            before = table.weight.detach().clone()
            optimizer.zero_grad()
            table(batch).square().sum().backward()
            if index == 1:
                gradient = table.weight.grad
                out[f"{name}: gradient layout"] = str(gradient.layout)
                if gradient.is_sparse:
                    # Row 3 was looked up twice; coalesce() adds its two entries.
                    out["sparse gradient rows"] = gradient.coalesce().indices()[0].tolist()
            optimizer.step()
            change = (table.weight.detach() - before).abs().sum(dim=1)
            out[f"{name}: rows moved by step {index}"] = torch.nonzero(change).flatten().tolist()
            moved[f"{name}, step {index}"] = change
    out["moved"] = moved
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(sparse_adam())
