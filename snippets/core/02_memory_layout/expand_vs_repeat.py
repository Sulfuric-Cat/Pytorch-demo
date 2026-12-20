"""expand shares, repeat copies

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


def expand_vs_repeat(rows: int = 3, times: int = 4) -> dict[str, Any]:
    """Two ways to make a column look like a matrix, with very different cost.

    `expand` sets the stride of the stretched dimension to 0 and allocates
    nothing; `repeat` writes the data out again. Broadcasting uses `expand`
    internally, which is why it is cheap.
    """
    column = torch.arange(rows, dtype=torch.float32).reshape(rows, 1)
    expanded = column.expand(rows, times)
    repeated = column.repeat(1, times)

    # Every element of a row of `expanded` is the same memory cell, so one
    # write to the source appears in all of them.
    column[0, 0] = 100.0
    seen_through_expand = expanded[0].tolist()
    seen_through_repeat = repeated[0].tolist()
    column[0, 0] = 0.0

    try:
        # In-place arithmetic on an expanded tensor is refused: several elements
        # are one memory cell, so "add 1 to each element" has no single meaning.
        expanded.add_(1)
        write = "no error"
    except RuntimeError as err:
        write = str(err)
    return {
        "column.shape": tuple(column.shape),
        "expand(rows, times).shape": tuple(expanded.shape),
        "expand stride": expanded.stride(),
        "expand storage bytes": expanded.untyped_storage().nbytes(),
        "expand shares storage": _shares(expanded, column),
        "repeat(1, times).shape": tuple(repeated.shape),
        "repeat stride": repeated.stride(),
        "repeat storage bytes": repeated.untyped_storage().nbytes(),
        "repeat shares storage": _shares(repeated, column),
        "row 0 of expand after column[0, 0] = 100": seen_through_expand,
        "row 0 of repeat after column[0, 0] = 100": seen_through_repeat,
        # -1 keeps a dimension as it is; expand_as copies the shape of another tensor.
        "column.expand(-1, 2).shape": tuple(column.expand(-1, 2).shape),
        "column.expand_as(repeated).shape": tuple(column.expand_as(repeated).shape),
        "expanded.is_contiguous()": expanded.is_contiguous(),
        "expanded.add_(1)": write,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(expand_vs_repeat())
