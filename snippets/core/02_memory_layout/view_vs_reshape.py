"""view or reshape

From torch-tour core/02, Storage, views, strides and memory layout. Runs on its own; needs torch.

Generated from src/torch_tour/core/t02_memory_layout.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _shares(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when both tensors are headers over the same storage."""
    # Comparing the storages' addresses is the public way to ask this question.
    # `a.data_ptr()` would not do: a slice starts at a different address although
    # it lives in the same buffer.
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def view_vs_reshape(rows: int = 3, cols: int = 4) -> dict[str, Any]:
    """`view` never copies and fails when it would have to; `reshape` copies silently.

    Use `view` when you rely on sharing (writes must reach the original), and
    `reshape` when you only care about the shape.
    """
    base = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    flipped = base.T  # same storage, non-contiguous

    try:
        flipped.view(-1)
        view_error = "no error"
    except RuntimeError as err:
        # A flat view of the transpose would need the elements in a different
        # order than the storage has, and no stride can express that.
        view_error = str(err)

    reshaped = flipped.reshape(-1)  # falls back to a copy
    same_shape = torch.empty(cols, rows)
    return {
        "base.view(-1) shares storage": _shares(base.view(-1), base),
        "base.reshape(-1) shares storage": _shares(torch.reshape(base, (-1,)), base),
        "base.T.view(-1)": view_error,
        "base.T.reshape(-1) shares storage": _shares(reshaped, base),
        "base.T.reshape(-1)": reshaped,
        # The explicit spelling of what reshape did, for when the copy should be visible.
        "base.T.contiguous().view(-1) equals it": torch.equal(
            flipped.contiguous().view(-1), reshaped
        ),
        # view_as / reshape_as take the target shape from another tensor.
        "base.view_as(empty(cols, rows)).shape": tuple(base.view_as(same_shape).shape),
        "base.T.reshape_as(base).shape": tuple(flipped.reshape_as(base).shape),
        # -1 asks for "whatever size makes the element count work out".
        "base.view(-1, 2).shape": tuple(base.view(-1, 2).shape),
        # A view can also reinterpret the bytes as another dtype of the same size.
        "base.view(torch.int32)[0, 1]": base.view(torch.int32)[0, 1].item(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(view_vs_reshape())
