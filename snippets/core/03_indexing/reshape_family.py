"""The reshape family

From torch-tour core/03, Indexing, joining and mutating. Runs on its own; needs torch.

Generated from src/torch_tour/core/t03_indexing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _shares(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def reshape_family() -> list[dict[str, Any]]:
    """Every function that changes shape or dimension order without changing values.

    None of them moves data when the input is contiguous: they return views.
    Reordering dimensions (`permute`, `transpose`) makes the result
    non-contiguous, which is when a later `reshape` has to copy.
    """
    x = torch.arange(24).reshape(2, 3, 4)
    one = torch.zeros(1, 3, 1, 4)
    calls = {
        "reshape(x, (6, 4))": lambda: torch.reshape(x, (6, 4)),
        "reshape(x, (-1, 2))": lambda: torch.reshape(x, (-1, 2)),
        "flatten(x)": lambda: torch.flatten(x),
        # flatten can merge just a range of dimensions, e.g. everything but the batch.
        "flatten(x, start_dim=1)": lambda: torch.flatten(x, start_dim=1),
        "ravel(x)": lambda: torch.ravel(x),
        # unflatten is the inverse: split one dimension into several.
        "unflatten(x, 2, (2, 2))": lambda: torch.unflatten(x, 2, (2, 2)),
        # squeeze with no dim removes every size-1 dimension, which silently
        # eats a batch of one; name the dimension to be safe.
        "squeeze(one)": lambda: torch.squeeze(one),
        "squeeze(one, 0)": lambda: torch.squeeze(one, 0),
        "squeeze(one, (0, 2))": lambda: torch.squeeze(one, (0, 2)),
        # Squeezing a dimension that is not of size 1 does nothing, without error.
        "squeeze(one, 1)": lambda: torch.squeeze(one, 1),
        "unsqueeze(x, 0)": lambda: torch.unsqueeze(x, 0),
        "unsqueeze(x, -1)": lambda: torch.unsqueeze(x, -1),
        "permute(x, (2, 0, 1))": lambda: torch.permute(x, (2, 0, 1)),
        "transpose(x, 0, 2)": lambda: torch.transpose(x, 0, 2),
        "swapaxes(x, 0, 2)": lambda: torch.swapaxes(x, 0, 2),
        "swapdims(x, 0, 2)": lambda: torch.swapdims(x, 0, 2),
        # movedim moves one dimension and keeps the order of the others.
        "movedim(x, 0, -1)": lambda: torch.movedim(x, 0, -1),
        "moveaxis(x, 0, -1)": lambda: torch.moveaxis(x, 0, -1),
        # t is for matrices only; adjoint swaps the last two dims (and conjugates).
        "t(x[0])": lambda: torch.t(x[0]),
        "adjoint(x)": lambda: torch.adjoint(x),
        "x.mT": lambda: x.mT,
        # A reshape after a permute cannot be expressed with strides: it copies.
        "reshape(permute(x, (2, 0, 1)), (6, 4))": lambda: torch.reshape(
            torch.permute(x, (2, 0, 1)), (6, 4)
        ),
    }
    rows = []
    for call, run in calls.items():
        result = run()
        rows.append(
            {
                "call": call,
                "result shape": tuple(result.shape),
                "is a view": _shares(result, x) or _shares(result, one),
                "contiguous": result.is_contiguous(),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(reshape_family())
