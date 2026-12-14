"""core/03 · Indexing, joining and mutating.

Most tensor code is moving values around: picking some, writing others, gluing
tensors together and cutting them apart. The functions look alike but differ in
three ways that matter: whether the result shares memory with the source, which
shape comes out, and what happens when two values land on the same cell.

Docs: https://docs.pytorch.org/docs/stable/torch.html#indexing-slicing-joining-mutating-ops
      https://docs.pytorch.org/docs/stable/tensors.html
"""

from __future__ import annotations

import inspect
import textwrap
from typing import Any

import torch

from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/03",
    title="Indexing, joining and mutating",
    summary=(
        "Slices, integer and boolean indexing; gather, scatter and their relatives drawn "
        "cell by cell; joining and splitting; the reshape family; and in-place versus "
        "out-of-place operations."
    ),
    apis=(
        # reading by index
        Api("torch.gather"),
        Api("torch.take_along_dim"),
        Api("torch.index_select"),
        Api("torch.take"),
        Api("torch.masked_select"),
        Api("torch.nonzero"),
        Api("torch.nonzero_static"),
        Api("torch.argwhere"),
        Api("torch.where"),
        Api("torch.narrow"),
        Api("torch.select"),
        Api("torch.unravel_index"),
        # writing by index
        Api("torch.scatter"),
        Api("torch.scatter_add"),
        Api("torch.scatter_reduce"),
        Api("torch.index_add"),
        Api("torch.index_copy"),
        # index_reduce warns at run time that it is in beta.
        Api("torch.index_reduce", stability="beta"),
        Api("torch.Tensor.index_fill"),
        Api("torch.masked_fill"),
        Api("torch.Tensor.masked_scatter"),
        Api("torch.Tensor.index_put_"),
        Api("torch.put"),
        Api("torch.diagonal_scatter"),
        Api("torch.select_scatter"),
        Api("torch.slice_scatter"),
        Api("torch.as_strided_scatter"),
        Api("torch.segment_reduce"),
        # joining
        Api("torch.cat"),
        Api("torch.concat"),
        Api("torch.concatenate"),
        Api("torch.stack"),
        Api("torch.hstack"),
        Api("torch.vstack"),
        Api("torch.row_stack"),
        Api("torch.dstack"),
        Api("torch.column_stack"),
        # splitting
        Api("torch.split"),
        Api("torch.tensor_split"),
        Api("torch.chunk"),
        Api("torch.unbind"),
        Api("torch.hsplit"),
        Api("torch.vsplit"),
        Api("torch.dsplit"),
        # changing shape
        Api("torch.reshape"),
        Api("torch.flatten"),
        Api("torch.ravel"),
        Api("torch.unflatten"),
        Api("torch.squeeze"),
        Api("torch.unsqueeze"),
        Api("torch.movedim"),
        Api("torch.moveaxis"),
        Api("torch.permute"),
        Api("torch.swapaxes"),
        Api("torch.swapdims"),
        Api("torch.transpose"),
        Api("torch.t"),
        Api("torch.adjoint"),
        # rearranging values
        Api("torch.tile"),
        Api("torch.repeat_interleave"),
        Api("torch.roll"),
        Api("torch.flip"),
        Api("torch.fliplr"),
        Api("torch.flipud"),
        Api("torch.rot90"),
        # in place
        Api("torch.Tensor.add_"),
        Api("torch.Tensor.scatter_"),
        Api("torch.Tensor.copy_"),
        Api("torch.add"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/stable/torch.html#indexing-slicing-joining-mutating-ops",
        "https://docs.pytorch.org/docs/stable/tensor_view.html",
        "https://numpy.org/doc/stable/user/basics.indexing.html",
    ),
)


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


@demo("Indexing forms: which return a view")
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


@demo("Assigning through an index")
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


@demo("Picking values: gather, take, index_select, masked_select")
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


@demo("Finding positions: nonzero, argwhere, where, unravel_index")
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


@demo("Writing values: scatter, index_add, masked_fill, where")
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


@demo("Reducing over segments")
def segment_sums() -> dict[str, Any]:
    """Three ways to reduce groups of elements: scatter_reduce, index_reduce, segment_reduce."""
    data = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    group = torch.tensor([0, 0, 1, 1, 1, 2])  # which group each element belongs to
    zeros = torch.zeros(3)
    return {
        "data": data,
        "group of each element": group,
        # Any order of groups works with scatter_reduce: it routes by index.
        "scatter_reduce 'sum'": torch.scatter_reduce(zeros, 0, group, data, reduce="sum"),
        "scatter_reduce 'mean' (include_self=False)": torch.scatter_reduce(
            zeros, 0, group, data, reduce="mean", include_self=False
        ),
        "scatter_reduce 'amax' (include_self=False)": torch.scatter_reduce(
            zeros, 0, group, data, reduce="amax", include_self=False
        ),
        "index_reduce 'amin' (include_self=False)": torch.index_reduce(
            zeros, 0, group, data, "amin", include_self=False
        ),
        # segment_reduce wants consecutive runs, given by their lengths. That is
        # the layout of ragged batches: a flat value tensor plus a lengths tensor.
        "segment_reduce(data, 'sum', lengths=[2, 3, 1])": torch.segment_reduce(
            data, "sum", lengths=torch.tensor([2, 3, 1])
        ),
        "segment_reduce(data, 'max', lengths=[2, 3, 1])": torch.segment_reduce(
            data, "max", lengths=torch.tensor([2, 3, 1])
        ),
    }


@demo("Joining: cat, stack and the *stack shortcuts")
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


@demo("Splitting: split, chunk, tensor_split, unbind")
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


@demo("The reshape family")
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


@demo("Rearranging values: tile, repeat_interleave, roll, flip, rot90")
def rearranging(shift: int = 1, turns: int = 1) -> dict[str, torch.Tensor]:
    """Functions that keep the values but move or repeat them. All of them copy."""
    x = _grid(2, 3)
    return {
        "x": x,
        # tile repeats the whole tensor; repeat_interleave repeats each element.
        "tile(x, (2, 2))": torch.tile(x, (2, 2)),
        "repeat_interleave(x, 2, dim=1)": torch.repeat_interleave(x, 2, dim=1),
        # A tensor of repeats gives each slice its own count.
        "repeat_interleave(x, tensor([1, 3]), dim=0)": torch.repeat_interleave(
            x, torch.tensor([1, 3]), dim=0
        ),
        # roll shifts with wrap-around along the given dimension...
        f"roll(x, {shift}, dims=1)": torch.roll(x, shift, dims=1),
        # ...and without dims it rolls the flattened tensor, crossing row ends.
        f"roll(x, {shift})": torch.roll(x, shift),
        "flip(x, (0,))": torch.flip(x, (0,)),
        "flip(x, (0, 1))": torch.flip(x, (0, 1)),
        "fliplr(x)": torch.fliplr(x),
        "flipud(x)": torch.flipud(x),
        # rot90 turns counter-clockwise for positive k, in the plane of two dims.
        f"rot90(x, {turns}, (0, 1))": torch.rot90(x, turns, (0, 1)),
    }


@demo("In place, out of place and out=")
def inplace_and_out() -> dict[str, Any]:
    """Three places a result can go: a new tensor, the input itself, or a buffer you own.

    In-place methods end in an underscore. They save an allocation, but they
    cannot change dtype or shape, and autograd forbids them where it still
    needs the old values.
    """
    x = torch.tensor([1.0, 2.0, 3.0])
    address = x.data_ptr()

    y = x.add(1)  # out of place: x is untouched
    out_of_place_new_memory = y.data_ptr() != address
    version_before = x._version

    z = x.add_(1)  # in place: returns x itself, so calls can be chained
    in_place_same_object = z is x
    # Every in-place write bumps a version counter; autograd uses it to notice
    # that a value it saved for the backward pass was overwritten.
    version_after = x._version

    x += 1  # augmented assignment on a tensor is the in-place op
    augmented_same_memory = x.data_ptr() == address
    alias = x
    x = x + 1  # this builds a new tensor and rebinds the name
    rebound = x is not alias

    # out= writes the result into an existing tensor of the right shape and
    # returns that tensor. Useful to reuse one buffer inside a loop.
    buffer = torch.empty(3)
    returned = torch.add(alias, 10, out=buffer)

    errors = {}
    try:
        torch.tensor([1, 2, 3]).add_(0.5)
    except RuntimeError as err:
        # The result would be float, but an in-place op must keep the int dtype.
        errors["int_tensor.add_(0.5)"] = str(err)
    try:
        torch.zeros(3, 1).add_(torch.ones(3, 4))
    except RuntimeError as err:
        # Broadcasting may stretch the other operand, never the one written to.
        errors["zeros(3, 1).add_(ones(3, 4))"] = str(err)
    try:
        torch.ones(3, requires_grad=True).add_(1)
    except RuntimeError as err:
        # A leaf that requires grad is a parameter: overwriting it outside
        # torch.no_grad() would hide the update from autograd.
        errors["leaf_requiring_grad.add_(1)"] = str(err)

    # copy_ is the in-place way to overwrite a tensor's values (it broadcasts
    # and casts); scatter_ is the in-place form of scatter.
    target = torch.zeros(2, 3, dtype=torch.int64)
    target.copy_(torch.tensor([1.9, 2.9, 3.9]))
    one_hot = torch.zeros(3, 4, dtype=torch.int64).scatter_(1, torch.tensor([[2], [0], [3]]), 1)
    return {
        "x.add(1) allocates": out_of_place_new_memory,
        "x.add_(1) returns x": in_place_same_object,
        "x._version before, after add_": (version_before, version_after),
        "x += 1 keeps the memory": augmented_same_memory,
        "x = x + 1 makes a new tensor": rebound,
        "torch.add(a, 10, out=buffer) is buffer": returned is buffer,
        "buffer": buffer,
        "errors": errors,
        "zeros(2, 3, int64).copy_([1.9, 2.9, 3.9])": target,
        "zeros(3, 4).scatter_(1, [[2], [0], [3]], 1)": one_hot,
    }
