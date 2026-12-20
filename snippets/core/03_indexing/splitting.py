"""Splitting: split, chunk, tensor_split, unbind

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


def splitting(length: int = 6, parts: int = 4) -> dict[str, Any]:
    """Cut a tensor into pieces. The integer argument means different things.

    For `split` it is the *size* of each piece; for `chunk` and `tensor_split`
    it is the *number* of pieces. All pieces are views of the input.
    """
    x = torch.arange(length)
    m = _grid(4, 6)
    cube = torch.arange(16).reshape(2, 2, 4)
    pieces = {
        f"split(x, {parts})  size {parts} each": torch.split(x, parts),
        "split(x, [1, length - 1])  given sizes": torch.split(x, [1, length - 1]),
        # chunk aims for equal pieces of size ceil(length / parts) and may
        # therefore return fewer pieces than asked.
        f"chunk(x, {parts})": torch.chunk(x, parts),
        # tensor_split always returns exactly `parts` pieces (some may be empty).
        f"tensor_split(x, {parts})": torch.tensor_split(x, parts),
        # A list means "cut before these positions".
        "tensor_split(x, [1, 3])  cut points": torch.tensor_split(x, [1, 3]),
        # unbind removes a dimension and returns its slices.
        "unbind(m, dim=0)": torch.unbind(m, dim=0),
        # hsplit / vsplit / dsplit are tensor_split along dims 1, 0 and 2.
        "hsplit(m, 3)": torch.hsplit(m, 3),
        "vsplit(m, [1])": torch.vsplit(m, [1]),
        "dsplit(cube, 2)": torch.dsplit(cube, 2),
    }
    table = [
        {
            "call": name,
            "pieces": len(parts_),
            "shapes": ", ".join(str(tuple(p.shape)) for p in parts_),
            "pieces are views": all(any(_shares(p, s) for s in (x, m, cube)) for p in parts_),
        }
        for name, parts_ in pieces.items()
    ]
    return {"pieces": pieces, "table": table}


if __name__ == "__main__":
    from pprint import pprint

    pprint(splitting())
