"""Indexing forms: which return a view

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


def _index_forms() -> dict[str, tuple[str, Any]]:
    """expression -> (kind, function of a 2-D tensor x)."""
    return {
        # --- basic indexing: integers, slices, None, Ellipsis. Always a view. ---
        "x[1]": ("basic", lambda x: x[1]),
        "x[1, 2]": ("basic", lambda x: x[1, 2]),
        "x[-1]": ("basic", lambda x: x[-1]),
        # A slice keeps the dimension, an integer drops it.
        "x[1:2]": ("basic", lambda x: x[1:2]),
        "x[1:, ::2]": ("basic", lambda x: x[1:, ::2]),
        "x[..., 0]": ("basic", lambda x: x[..., 0]),
        "x[None]": ("basic", lambda x: x[None]),
        "x[:, None, :]": ("basic", lambda x: x[:, None, :]),
        # A 0-dimensional integer tensor counts as an integer.
        "x[torch.tensor(1)]": ("basic", lambda x: x[torch.tensor(1)]),
        # --- advanced indexing: lists or tensors of integers. Always a copy. ---
        "x[[1]]": ("integer array", lambda x: x[[1]]),
        "x[[0, 2]]": ("integer array", lambda x: x[[0, 2]]),
        "x[:, [0, 0, 3]]": ("integer array", lambda x: x[:, [0, 0, 3]]),
        # Two index arrays are paired element by element: cells (0, 1) and (2, 3).
        "x[[0, 2], [1, 3]]": ("integer array", lambda x: x[[0, 2], [1, 3]]),
        # To get the 2 x 2 block instead, make the arrays broadcast against each other.
        "x[[[0], [2]], [1, 3]]": ("integer array", lambda x: x[[[0], [2]], [1, 3]]),
        "x[1, [0, 2]]": ("integer array", lambda x: x[1, [0, 2]]),
        # --- boolean masks: also a copy, and the result is as long as the mask has Trues. ---
        "x[x > 10]": ("boolean mask", lambda x: x[x > 10]),
        "x[x[:, 0] > 5]": ("boolean mask", lambda x: x[x[:, 0] > 5]),
        "x[:, torch.tensor([True, False, True, False])]": (
            "boolean mask",
            lambda x: x[:, torch.tensor([True, False, True, False])],
        ),
    }


def indexing_forms() -> list[dict[str, Any]]:
    """Every way to write `x[...]`, with the shape it returns and whether it copies.

    The rule: integers, slices, `None` and `...` only change the header, so the
    result is a view. A list, an integer tensor or a boolean mask selects
    arbitrary cells, which no stride can describe, so the result is a copy.
    """
    x = _grid(3, 4)
    rows = []
    for expression, (kind, pick) in _index_forms().items():
        result = pick(x)
        rows.append(
            {
                "expression": expression,
                "kind": kind,
                "result shape": tuple(result.shape),
                "is a view": _shares(result, x),
                "result": result.tolist(),
            }
        )
    try:
        x[::-1]
        reverse = "no error"
    except ValueError as err:
        # Unlike NumPy, strides cannot be negative, so there is no reversed view.
        reverse = str(err)
    rows.append(
        {
            "expression": "x[::-1]",
            "kind": "not supported; use x.flip(0)",
            "result shape": tuple(x.flip(0).shape),
            "is a view": _shares(x.flip(0), x),
            "result": reverse,
        }
    )
    # In 3-D: when the index arrays are separated by a slice, the dimension they
    # produce moves to the front; when they are adjacent it stays in place.
    y = torch.zeros(2, 3, 4)
    for expression, result in {
        "y[:, [0, 1], [0, 1]]  (y is 2x3x4)": y[:, [0, 1], [0, 1]],
        "y[[0, 1], :, [0, 1]]  (y is 2x3x4)": y[[0, 1], :, [0, 1]],
        "y[[0, 1, 1, 0, 1]]  (y is 2x3x4)": y[[0, 1, 1, 0, 1]],
    }.items():
        rows.append(
            {
                "expression": expression,
                "kind": "integer array",
                "result shape": tuple(result.shape),
                "is a view": _shares(result, y),
                "result": "",
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(indexing_forms())
