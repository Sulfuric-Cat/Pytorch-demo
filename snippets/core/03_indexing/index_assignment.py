"""Assigning through an index

From torch-tour core/03, Indexing, joining and mutating. Runs on its own; needs torch.

Generated from src/torch_tour/core/t03_indexing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _grid(rows: int, cols: int) -> torch.Tensor:
    """A matrix whose values spell their own position: row * 10 + column."""
    # With values like 21 ("row 2, column 1") a result can be read back to the
    # cells it came from without any arrows.
    return torch.arange(rows).reshape(rows, 1) * 10 + torch.arange(cols)


def index_assignment() -> dict[str, Any]:
    """`x[index] = value` always writes into `x`, but three details bite.

    Reading with an advanced index copies; writing with one does not, because
    `x[i] = v` is a single call (`index_put_`) on `x` itself.
    """
    x = _grid(3, 4)
    x[[0, 2]] = -1
    after_assignment = x.clone()

    # Pitfall 1: chaining. The first index makes a copy, the write goes into it.
    x = _grid(3, 4)
    x[[0, 2]][:, 0] = -1
    chained_changed = bool((x == -1).any())
    # Basic indexing first gives a view, so the same chain does write through.
    x[0:1][:, 0] = -1
    chained_view_changed = bool((x == -1).any())

    # Pitfall 2: repeated indices. Each cell is written once, not accumulated.
    counts = torch.zeros(4, dtype=torch.int64)
    hits = torch.tensor([0, 0, 0, 2])
    counts[hits] += 1
    counted_wrong = counts.clone()
    # index_put_ with accumulate=True (or index_add_) adds every occurrence.
    counts = torch.zeros(4, dtype=torch.int64)
    counts.index_put_((hits,), torch.ones(4, dtype=torch.int64), accumulate=True)

    # Pitfall 3: the value is broadcast to the selected shape and cast to x's dtype.
    x = _grid(3, 4)
    x[:, 1] = torch.tensor([7.9, 8.9, 9.9])
    return {
        "x after x[[0, 2]] = -1": after_assignment,
        "x[[0, 2]][:, 0] = -1 changed x": chained_changed,
        "x[0:1][:, 0] = -1 changed x": chained_view_changed,
        "counts[[0, 0, 0, 2]] += 1": counted_wrong,
        "index_put_(..., accumulate=True)": counts,
        "int column after assigning [7.9, 8.9, 9.9]": x[:, 1],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(index_assignment())
