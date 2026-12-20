"""Joining: cat, stack and the *stack shortcuts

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


def _shares(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def joining() -> dict[str, Any]:
    """Glue two tensors together in every available way and compare the shapes.

    `cat` joins along an existing dimension (all other sizes must match);
    `stack` makes a new one (all sizes must match). The h/v/d/column variants
    are those two with a fixed dimension and some promotion of 1-D inputs.
    """
    a, b = _grid(2, 3), _grid(2, 3) + 50
    u, v = torch.tensor([1, 2, 3]), torch.tensor([51, 52, 53])
    joiners = {
        "cat(dim=0)": lambda p, q: torch.cat([p, q], dim=0),
        "cat(dim=-1)": lambda p, q: torch.cat([p, q], dim=-1),
        "stack(dim=0)": lambda p, q: torch.stack([p, q], dim=0),
        "stack(dim=-1)": lambda p, q: torch.stack([p, q], dim=-1),
        # vstack / hstack / dstack join along dims 0, 1 and 2, first promoting
        # inputs to at least 1, 2 or 3 dimensions.
        "vstack": lambda p, q: torch.vstack([p, q]),
        "hstack": lambda p, q: torch.hstack([p, q]),
        "dstack": lambda p, q: torch.dstack([p, q]),
        # column_stack turns 1-D inputs into columns, then joins like hstack.
        "column_stack": lambda p, q: torch.column_stack([p, q]),
    }
    results = {name: join(a, b) for name, join in joiners.items()}
    table = [
        {
            "function": name,
            "two (2, 3) inputs": tuple(results[name].shape),
            "two (3,) inputs": tuple(join(u, v).shape),
        }
        for name, join in joiners.items()
    ]
    aliases = {
        "concat is cat": torch.equal(torch.concat([a, b]), torch.cat([a, b])),
        "concatenate is cat": torch.equal(torch.concatenate([a, b], 1), torch.cat([a, b], 1)),
        "row_stack is vstack": torch.equal(torch.row_stack([a, b]), torch.vstack([a, b])),
        # Joining always copies: the result owns new memory.
        "cat result shares storage with a": _shares(results["cat(dim=0)"], a),
    }
    return {"a": a, "b": b, "results": results, "table": table, "aliases": aliases}


if __name__ == "__main__":
    from pprint import pprint

    pprint(joining())
