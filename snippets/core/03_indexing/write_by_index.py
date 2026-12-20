"""Writing values: scatter, index_add, masked_fill, where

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


def _write_ops() -> dict[str, Any]:
    """name -> function building the panels of one "write by index" call."""
    base = torch.zeros(3, 4, dtype=torch.int64)
    src = _grid(2, 4) + 11  # 11..14, 21..24: nonzero, so written cells stand out

    def scatter_rows():
        # scatter(dim=0) is gather backwards: base[index[i][j]][j] = src[i][j].
        index = torch.tensor([[0, 1, 2, 0], [2, 0, 0, 1]])
        return {
            "base": base,
            "index": index,
            "src": src,
            "result": torch.scatter(base, 0, index, src),
        }

    def scatter_value():
        # With value= one number is written everywhere: this builds one-hot rows.
        index = torch.tensor([[2], [0], [3]])
        return {"base": base, "index": index, "result": torch.scatter(base, 1, index, value=1)}

    def scatter_add_collide():
        # In columns 0, 1 and 2 both source rows aim at the same cell. scatter
        # would keep one of the two (which one is not defined); scatter_add sums them.
        index = torch.tensor([[0, 1, 2, 0], [0, 1, 2, 2]])
        return {
            "base": base,
            "index": index,
            "src": src,
            "result": torch.scatter_add(base, 0, index, src),
        }

    def scatter_reduce_amax():
        # scatter_reduce generalises the sum: here colliding cells keep the maximum.
        # include_self=False leaves the base's own zeros out of the reduction.
        index = torch.tensor([[0, 1, 2, 0], [0, 1, 2, 2]])
        result = torch.scatter_reduce(base, 0, index, src, reduce="amax", include_self=False)
        return {"base": base, "index": index, "src": src, "result": result}

    def index_add_rows():
        # index_add adds whole rows of src onto the rows named by a 1-D index;
        # a repeated index accumulates, which plain `x[index] += src` would not.
        index = torch.tensor([2, 2])
        return {
            "base": base,
            "index": index,
            "src": src,
            "result": torch.index_add(base, 0, index, src),
        }

    def index_copy_rows():
        index = torch.tensor([2, 0])
        return {
            "base": base,
            "index": index,
            "src": src,
            "result": torch.index_copy(base, 0, index, src),
        }

    def index_fill_columns():
        index = torch.tensor([0, 3])
        return {"base": base, "index": index, "result": base.index_fill(1, index, 7)}

    def index_reduce_rows():
        # index_reduce is index_add with another reduction, here a product.
        ones = torch.ones(3, 4, dtype=torch.int64)
        index = torch.tensor([1, 1])
        small = torch.tensor([[2, 3, 4, 5], [2, 2, 2, 2]])
        return {
            "base": ones,
            "index": index,
            "src": small,
            "result": torch.index_reduce(ones, 0, index, small, "prod"),
        }

    def masked_fill_cells():
        mask = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 0, 1]], dtype=torch.bool)
        return {"base": base, "mask": mask, "result": torch.masked_fill(base, mask, 9)}

    def masked_scatter_cells():
        # masked_scatter fills the True cells, in row-major order, with the
        # first elements of src: positions in src do not matter, only its order.
        mask = torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 0, 1]], dtype=torch.bool)
        return {"base": base, "mask": mask, "src": src, "result": base.masked_scatter(mask, src)}

    def where_choose():
        # where with three arguments chooses cell by cell between two tensors.
        a, b = _grid(3, 4), -_grid(3, 4)
        mask = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=torch.bool)
        return {"mask": mask, "a": a, "b": b, "result": torch.where(mask, a, b)}

    def put_flat():
        # put is take backwards: positions count through the flattened tensor.
        index = torch.tensor([0, 5, 11])
        values = torch.tensor([7, 8, 9])
        return {
            "base": base,
            "index": index,
            "src": values,
            "result": torch.put(base, index, values),
        }

    def diagonal_embed():
        # The *_scatter functions are the out-of-place form of "write into a view".
        values = torch.tensor([7, 8, 9])
        return {"base": base, "src": values, "result": torch.diagonal_scatter(base, values)}

    def select_embed():
        values = torch.tensor([7, 8, 9, 6])
        return {"base": base, "src": values, "result": torch.select_scatter(base, values, 0, 1)}

    def slice_embed():
        values = torch.tensor([[7, 8], [9, 6], [5, 4]])
        result = torch.slice_scatter(base, values, dim=1, start=0, end=4, step=2)
        return {"base": base, "src": values, "result": result}

    def as_strided_embed():
        # The most general of the family: write where as_strided(size, stride) would read.
        values = torch.tensor([[7, 8], [9, 6]])
        result = torch.as_strided_scatter(base, values, (2, 2), (4, 3))
        return {"base": base, "src": values, "result": result}

    return {
        "scatter(base, 0, index, src)": scatter_rows,
        "scatter(base, 1, index, value=1)": scatter_value,
        "scatter_add(base, 0, index, src)": scatter_add_collide,
        "scatter_reduce(base, 0, index, src, 'amax', include_self=False)": scatter_reduce_amax,
        "index_add(base, 0, index, src)": index_add_rows,
        "index_copy(base, 0, index, src)": index_copy_rows,
        "base.index_fill(1, index, 7)": index_fill_columns,
        "index_reduce(base, 0, index, src, 'prod')": index_reduce_rows,
        "masked_fill(base, mask, 9)": masked_fill_cells,
        "base.masked_scatter(mask, src)": masked_scatter_cells,
        "where(mask, a, b)": where_choose,
        "put(base, index, src)": put_flat,
        "diagonal_scatter(base, src)": diagonal_embed,
        "select_scatter(base, src, 0, 1)": select_embed,
        "slice_scatter(base, src, dim=1, step=2)": slice_embed,
        "as_strided_scatter(base, src, (2, 2), (4, 3))": as_strided_embed,
    }


def write_by_index(op: str = "scatter(base, 0, index, src)") -> dict[str, Any]:
    """One "write by index" function, as base, index, source and result.

    All of these are out-of-place: they return a new tensor and leave `base`
    alone. Each has an in-place twin with a trailing underscore (`scatter_`).
    `written` marks the result cells that differ from the base.
    """
    ops = _write_ops()
    if op not in ops:
        raise ValueError(f"op must be one of {list(ops)}")
    panels = ops[op]()
    result = panels["result"]
    # `where` has no base: it builds its result from two inputs.
    base = panels.get("base")
    return {
        "op": op,
        "code": _code(ops[op]),
        "panels": panels,
        "written": result != base if base is not None else torch.ones_like(result).bool(),
        "base unchanged": base is None or not _shares(result, base),
        "choices": list(ops),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(write_by_index())
