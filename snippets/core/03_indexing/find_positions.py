"""Finding positions: nonzero, argwhere, where, unravel_index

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


def find_positions() -> dict[str, Any]:
    """Turn a condition into indices, and flat indices into coordinates."""
    x = _grid(3, 4)
    mask = x % 3 == 0  # true at the cells holding 0, 3, 12 and 21

    rows, cols = torch.nonzero(mask, as_tuple=True)
    flat = torch.tensor([0, 5, 11])
    return {
        "mask": mask,
        # One row per true cell, one column per dimension.
        "nonzero(mask)": torch.nonzero(mask),
        "argwhere(mask) is the same": torch.equal(torch.argwhere(mask), torch.nonzero(mask)),
        # as_tuple=True gives one index tensor per dimension, ready to index with.
        "nonzero(mask, as_tuple=True)": (rows.tolist(), cols.tolist()),
        "x[rows, cols]": x[rows, cols],
        # where with one argument is exactly nonzero(as_tuple=True).
        "where(mask)": tuple(t.tolist() for t in torch.where(mask)),
        # The number of hits depends on the data. nonzero_static fixes the output
        # size instead (padding with fill_value), which compilers and exporters need.
        "nonzero_static(mask, size=6, fill_value=-1)": torch.nonzero_static(
            mask, size=6, fill_value=-1
        ),
        # unravel_index converts positions in the flattened tensor to coordinates.
        "unravel_index([0, 5, 11], (3, 4))": tuple(
            t.tolist() for t in torch.unravel_index(flat, (3, 4))
        ),
        "x.flatten()[[0, 5, 11]]": x.flatten()[flat],
        # The flat position of the largest element, turned into (row, column).
        "unravel_index(x.argmax(), x.shape)": tuple(
            int(i) for i in torch.unravel_index(x.argmax(), x.shape)
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(find_positions())
