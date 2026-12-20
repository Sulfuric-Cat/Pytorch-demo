"""Picking values: gather, take, index_select, masked_select

From torch-tour core/03, Indexing, joining and mutating. Runs on its own; needs torch.

Generated from src/torch_tour/core/t03_indexing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import inspect
import textwrap
from typing import Any

import torch


def _grid(rows: int, cols: int) -> torch.Tensor:
    """A matrix whose values spell their own position: row * 10 + column."""
    # With values like 21 ("row 2, column 1") a result can be read back to the
    # cells it came from without any arrows.
    return torch.arange(rows).reshape(rows, 1) * 10 + torch.arange(cols)


def _shares(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def _code(fn: Any) -> str:
    """Source of one of the small builder functions below, for display next to its figure."""
    return textwrap.dedent(inspect.getsource(fn))


def _read_ops() -> dict[str, Any]:
    """name -> function building the panels of one "pick values by index" call."""
    x = _grid(3, 4)

    def gather_rows():
        # gather(dim=1): out[i][j] = x[i][index[i][j]]. The index has the shape
        # of the output and says, per row, which column to read.
        index = torch.tensor([[0, 0], [3, 1], [2, 2]])
        return {"x": x, "index": index, "result": torch.gather(x, 1, index)}

    def gather_columns():
        # gather(dim=0): out[i][j] = x[index[i][j]][j]. Now the index names a row.
        index = torch.tensor([[2, 1, 0, 0], [0, 1, 2, 2]])
        return {"x": x, "index": index, "result": torch.gather(x, 0, index)}

    def take_along():
        # take_along_dim is gather that broadcasts its index. Paired with
        # argsort/argmax it applies "the positions found in one tensor" to another.
        keys = torch.tensor([[7, 2, 9, 4], [1, 8, 3, 6], [5, 6, 0, 2]])
        order = keys.argsort(dim=1)
        return {
            "x": x,
            "keys": keys,
            "index": order,
            "result": torch.take_along_dim(x, order, dim=1),
        }

    def index_select_rows():
        # index_select keeps whole slices: one 1-D index, applied along one dim.
        index = torch.tensor([2, 0, 0])
        return {"x": x, "index": index, "result": torch.index_select(x, 0, index)}

    def index_select_columns():
        index = torch.tensor([3, 1])
        return {"x": x, "index": index, "result": torch.index_select(x, 1, index)}

    def take_flat():
        # take treats the input as if it were flattened; the result has the index's shape.
        index = torch.tensor([[0, 5], [11, 6]])
        return {"x": x, "index": index, "result": torch.take(x, index)}

    def masked():
        # A mask picks a data-dependent number of cells, so the result is always 1-D.
        mask = (x % 2 == 1) & (x > 10)
        return {"x": x, "mask": mask, "result": torch.masked_select(x, mask)}

    def pairs():
        # Advanced indexing with two arrays reads the cells (rows[k], cols[k]).
        rows, cols = torch.tensor([0, 1, 2, 2]), torch.tensor([3, 1, 0, 3])
        return {"x": x, "index": torch.stack([rows, cols]), "result": x[rows, cols]}

    def narrowed():
        # narrow(dim, start, length) is the slice x[:, 1:3] as a function: a view.
        return {"x": x, "result": torch.narrow(x, 1, 1, 2)}

    def selected():
        # select(dim, index) is x[:, 2]: it drops the dimension. Also a view.
        return {"x": x, "result": torch.select(x, 1, 2)}

    return {
        "gather(x, 1, index)": gather_rows,
        "gather(x, 0, index)": gather_columns,
        "take_along_dim(x, keys.argsort(1), 1)": take_along,
        "index_select(x, 0, index)": index_select_rows,
        "index_select(x, 1, index)": index_select_columns,
        "take(x, index)": take_flat,
        "masked_select(x, mask)": masked,
        "x[rows, cols]": pairs,
        "narrow(x, 1, 1, 2)": narrowed,
        "select(x, 1, 2)": selected,
    }


def pick_by_index(op: str = "gather(x, 1, index)") -> dict[str, Any]:
    """One "read by index" function, as source cells, index and result.

    The source holds `row * 10 + column`, so every value in the result names
    the cell it was read from. `used` marks the source cells that were read.
    """
    ops = _read_ops()
    if op not in ops:
        raise ValueError(f"op must be one of {list(ops)}")
    panels = ops[op]()
    x, result = panels["x"], panels["result"]
    return {
        "op": op,
        # The few lines that made these panels, so the GUI can show the exact call.
        "code": _code(ops[op]),
        "panels": panels,
        # Values are unique, so membership tells which source cells were read.
        # (contiguous() because isin rejects a non-contiguous second argument here.)
        "used": torch.isin(x, result.contiguous()),
        "result shape": tuple(result.shape),
        "result shares storage with x": _shares(result, x),
        "choices": list(ops),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(pick_by_index())
