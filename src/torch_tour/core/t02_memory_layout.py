"""core/02 · Storage, views, strides and memory layout.

A tensor is a small header (shape, strides, offset, dtype) pointing into a flat
block of bytes called its storage. Slicing, transposing and reshaping usually
build a new header over the same bytes, which is why they are free and also why
a write through one tensor can show up in another. This topic makes the header
visible so that "is this a copy?" stops being a guess.

Docs: https://docs.pytorch.org/docs/stable/tensor_view.html
      https://docs.pytorch.org/docs/stable/storage.html
      https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch-memory-format
"""

from __future__ import annotations

from typing import Any

import torch

from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/02",
    title="Storage, views, strides and memory layout",
    summary=(
        "What a tensor really is: a flat buffer plus a shape, strides and an offset. "
        "Which operations share that buffer, when a copy is forced, and how memory "
        "formats such as channels_last reorder it."
    ),
    apis=(
        Api("torch.UntypedStorage"),
        Api("torch.Tensor.untyped_storage"),
        Api("torch.Tensor.data_ptr"),
        Api("torch.Tensor.storage_offset"),
        Api("torch.Tensor.stride"),
        Api("torch.Tensor.element_size"),
        Api("torch.Tensor.set_"),
        Api("torch.Tensor.is_contiguous"),
        Api("torch.Tensor.contiguous"),
        Api("torch.Tensor.view"),
        Api("torch.Tensor.view_as"),
        Api("torch.reshape"),
        Api("torch.Tensor.reshape_as"),
        Api("torch.as_strided"),
        Api("torch.Tensor.unfold"),
        Api("torch.Tensor.expand"),
        Api("torch.Tensor.expand_as"),
        Api("torch.Tensor.repeat"),
        Api("torch.memory_format"),
        Api("torch.contiguous_format"),
        Api("torch.channels_last"),
        Api("torch.channels_last_3d"),
        Api("torch.preserve_format"),
        Api("torch.clone"),
        Api("torch.detach"),
        Api("torch.Tensor.T"),
        Api("torch.Tensor.mT"),
        Api("torch.Tensor.H"),
        Api("torch.Tensor.mH"),
        Api("torch.adjoint"),
        Api("torch.diagonal"),
        Api("torch.movedim"),
        Api("torch.narrow"),
        Api("torch.permute"),
        Api("torch.select"),
        Api("torch.squeeze"),
        Api("torch.unsqueeze"),
        Api("torch.swapaxes"),
        Api("torch.swapdims"),
        Api("torch.t"),
        Api("torch.transpose"),
        Api("torch.unbind"),
        Api("torch.unflatten"),
        Api("torch.flatten"),
        Api("torch.split"),
        Api("torch.chunk"),
        Api("torch.tensor_split"),
        Api("torch.hsplit"),
        Api("torch.vsplit"),
        Api("torch.dsplit"),
        Api("torch.view_as_real"),
        Api("torch.Tensor.real"),
        Api("torch.Tensor.imag"),
        Api("torch.alias_copy"),
        Api("torch.as_strided_copy"),
        Api("torch.detach_copy"),
        Api("torch.diagonal_copy"),
        Api("torch.expand_copy"),
        Api("torch.narrow_copy"),
        Api("torch.permute_copy"),
        Api("torch.select_copy"),
        Api("torch.slice_copy"),
        Api("torch.squeeze_copy"),
        Api("torch.t_copy"),
        Api("torch.transpose_copy"),
        Api("torch.unfold_copy"),
        Api("torch.unsqueeze_copy"),
        Api("torch.view_copy"),
        Api("torch.split_copy"),
        Api("torch.split_with_sizes_copy"),
        Api("torch.unbind_copy"),
        Api("torch.view_as_real_copy"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/stable/tensor_view.html",
        "https://docs.pytorch.org/docs/stable/storage.html",
        "https://docs.pytorch.org/docs/stable/tensor_attributes.html",
        "https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html",
    ),
)


def _shares(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when both tensors are headers over the same storage."""
    # Comparing the storages' addresses is the public way to ask this question.
    # `a.data_ptr()` would not do: a slice starts at a different address although
    # it lives in the same buffer.
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def _positions(t: torch.Tensor) -> torch.Tensor:
    """Storage index of every element of `t`, computed from its header alone."""
    # element [i, j, ...] lives at  offset + i * stride[0] + j * stride[1] + ...
    position = torch.full(tuple(t.shape), t.storage_offset(), dtype=torch.int64)
    for dim, (size, stride) in enumerate(zip(t.shape, t.stride(), strict=True)):
        steps = torch.arange(size) * stride
        # Reshape so that `steps` runs along dimension `dim` and broadcasts over the rest.
        position += steps.reshape([-1 if d == dim else 1 for d in range(t.ndim)])
    return position


@demo("One storage, many tensors")
def storage_and_views(rows: int = 3, cols: int = 4) -> list[dict[str, Any]]:
    """The header of a tensor and of several views of it.

    Every row is a different tensor object, yet all but the last point into the
    same storage: only shape, strides and offset differ.
    """
    base = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    candidates = {
        "base": base,
        "base[1:]": base[1:],
        "base[:, 1]": base[:, 1],
        "base[:, ::2]": base[:, ::2],
        "base.T": base.T,
        "base.view(-1)": base.view(-1),
        "base.unsqueeze(0)": base.unsqueeze(0),
        # clone is the one entry that allocates a new buffer.
        "base.clone()": base.clone(),
    }
    out = []
    for name, t in candidates.items():
        out.append(
            {
                "tensor": name,
                "shape": tuple(t.shape),
                "stride": t.stride(),
                "storage_offset": t.storage_offset(),
                # data_ptr is the address of the tensor's first element, so it
                # moves with the offset: storage address + offset * element size.
                "data_ptr - storage ptr (bytes)": t.data_ptr() - t.untyped_storage().data_ptr(),
                "storage bytes": t.untyped_storage().nbytes(),
                "shares base's storage": _shares(t, base),
            }
        )
    return out


@demo("Strides: how a shape is laid over the flat buffer")
def stride_map(rows: int = 3, cols: int = 4, view: str = "transpose") -> dict[str, Any]:
    """Where each element of a view sits in the 1-D storage.

    The stride of a dimension is how many storage slots to skip when that index
    grows by one. A view never moves data: it only changes these numbers.
    """
    # The base holds 0..n-1 in order, so each value is also its storage position.
    # That lets the formula below be checked against the values themselves.
    base = torch.arange(rows * cols).reshape(rows, cols)
    views = {
        "original": base,
        "transpose": base.T,
        "slice with step": base[:, ::2],
        "one row": base[rows - 1],
        "one column": base[:, 1],
        "diagonal": base.diagonal(),
        # expand repeats a column by giving its dimension stride 0: every index
        # along that dimension lands on the same slot.
        "expand a column": base[:, :1].expand(rows, cols),
    }
    if view not in views:
        raise ValueError(f"view must be one of {list(views)}")
    v = views[view]
    return {
        "view": view,
        "storage": base.reshape(-1),
        "shape": tuple(v.shape),
        "stride": v.stride(),
        "storage_offset": v.storage_offset(),
        "positions": _positions(v),
        "values": v,
        "is_contiguous": v.is_contiguous(),
        "choices": list(views),
    }


@demo("Contiguous or not")
def contiguity(rows: int = 3, cols: int = 4) -> list[dict[str, Any]]:
    """Which views are contiguous, and what `contiguous()` does about it.

    Contiguous means: walking the tensor in row-major order (last index fastest)
    visits storage slots one after another. Some operations, `view` among them,
    need that, and many kernels are faster when it holds.
    """
    base = torch.arange(rows * cols, dtype=torch.float32).reshape(rows, cols)
    out = []
    for name, t in {
        "base": base,
        # A block of whole rows is still one unbroken run of storage.
        "base[1:]": base[1:],
        "base[:, 1:]": base[:, 1:],
        "base[:, ::2]": base[:, ::2],
        "base.T": base.T,
        "base[:, :1].expand(rows, cols)": base[:, :1].expand(rows, cols),
    }.items():
        fixed = t.contiguous()
        out.append(
            {
                "tensor": name,
                "stride": t.stride(),
                "is_contiguous": t.is_contiguous(),
                # contiguous() is free when nothing has to change: it returns
                # the same object. Otherwise it copies into a fresh buffer.
                "contiguous() returns self": fixed is t,
                "contiguous() copied": not _shares(fixed, t),
                "stride after contiguous()": fixed.stride(),
            }
        )
    return out


@demo("view or reshape")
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


@demo("as_strided and unfold: sliding windows without copying")
def sliding_windows(length: int = 8, window: int = 3, step: int = 1) -> dict[str, Any]:
    """Overlapping windows of a signal as a 2-D view of the same storage.

    `as_strided` sets size and strides by hand. It is the escape hatch behind
    every other view op. It only checks that the view stays inside the storage,
    so a wrong stride gives wrong numbers rather than an error; prefer `unfold`,
    which computes the same view from a window size and a step.
    """
    signal = torch.arange(length, dtype=torch.float32)
    count = (length - window) // step + 1
    # Row r starts `step` slots after row r-1; inside a row elements are adjacent.
    windows = torch.as_strided(signal, size=(count, window), stride=(step, 1))
    unfolded = signal.unfold(0, window, step)

    # Writing through overlapping windows is a trap: nothing checks that the
    # windows share slots, so each slot is updated once per window containing it.
    counter = torch.zeros(length)
    torch.as_strided(counter, (count, window), (step, 1)).add_(1)
    return {
        "signal": signal,
        "as_strided(signal, (count, window), (step, 1))": windows,
        "equals signal.unfold(0, window, step)": torch.equal(windows, unfolded),
        "shares storage": _shares(windows, signal),
        "elements in the view": windows.numel(),
        "elements in storage": signal.numel(),
        "moving average from the view": windows.mean(dim=1),
        "zeros(length) after add_(1) through its windows": counter,
    }


@demo("expand shares, repeat copies")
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


@demo("Memory formats: NCHW shape, NHWC bytes")
def memory_formats(channels: int = 3, height: int = 2, width: int = 2) -> dict[str, Any]:
    """`channels_last` reorders the storage of an image batch but not its shape.

    Indexing stays `x[n, c, h, w]`; only the strides change, so that the values
    of one pixel's channels sit next to each other. Convolution kernels on many
    backends (cuDNN, oneDNN, XNNPACK) are faster with that layout.
    """
    n = 2
    x = torch.arange(n * channels * height * width, dtype=torch.float32)
    x = x.reshape(n, channels, height, width)
    y = x.to(memory_format=torch.channels_last)

    def storage_order(t: torch.Tensor) -> torch.Tensor:
        # Read the buffer front to back, ignoring the tensor's own strides.
        return torch.as_strided(t, (t.numel(),), (1,), 0)

    # A tensor that holds its own channel index shows which channel each storage slot is.
    channel_of = torch.arange(channels).reshape(1, channels, 1, 1).expand_as(x)
    conv = torch.nn.Conv2d(channels, 4, kernel_size=1)
    volume = torch.zeros(1, 2, 2, 2, 2).to(memory_format=torch.channels_last_3d)
    return {
        "shape (both)": tuple(y.shape),
        "values equal": torch.equal(x, y),
        "stride contiguous_format": x.stride(),
        "stride channels_last": y.stride(),
        "y.is_contiguous()": y.is_contiguous(),
        "y.is_contiguous(memory_format=channels_last)": y.is_contiguous(
            memory_format=torch.channels_last
        ),
        "storage order contiguous_format": storage_order(x)[: channels * 4],
        "storage order channels_last": storage_order(y)[: channels * 4],
        "channel of each slot, contiguous_format": storage_order(
            channel_of.contiguous(memory_format=torch.contiguous_format)
        ),
        "channel of each slot, channels_last": storage_order(
            channel_of.contiguous(memory_format=torch.channels_last)
        ),
        # Operators keep the format of their input, so converting the input (and
        # the model, with model.to(memory_format=...)) once is enough.
        "conv(y) is channels_last": conv(y).is_contiguous(memory_format=torch.channels_last),
        "conv(x) is channels_last": conv(x).is_contiguous(memory_format=torch.channels_last),
        "(y * 2) is channels_last": (y * 2).is_contiguous(memory_format=torch.channels_last),
        # preserve_format is the default of clone and the *_like factories:
        # "use whatever layout the input has".
        "y.clone() stride (preserve_format)": y.clone(memory_format=torch.preserve_format).stride(),
        "y.clone(memory_format=contiguous_format) stride": y.clone(
            memory_format=torch.contiguous_format
        ).stride(),
        # Plain contiguous() means contiguous_format, so it undoes channels_last.
        "y.contiguous() stride": y.contiguous().stride(),
        # 5-D tensors (N, C, D, H, W) have their own channels-last format.
        "channels_last_3d stride of (1, 2, 2, 2, 2)": volume.stride(),
        "type(torch.channels_last)": type(torch.channels_last).__name__,
        "is a torch.memory_format": isinstance(torch.channels_last, torch.memory_format),
    }


def _view_ops() -> dict[str, Any]:
    """Every op on the "Tensor Views" docs page, as name -> function of a (2, 3, 4) tensor."""
    return {
        "basic indexing x[0, 1:, ::2]": lambda x: x[0, 1:, ::2],
        "adjoint": lambda x: torch.adjoint(x),
        "as_strided": lambda x: torch.as_strided(x, (2, 2), (1, 2)),
        "detach": lambda x: torch.detach(x),
        "diagonal": lambda x: torch.diagonal(x, dim1=1, dim2=2),
        "expand": lambda x: x[:, :1].expand(2, 3, 4),
        "expand_as": lambda x: x[:, :1].expand_as(x),
        "movedim": lambda x: torch.movedim(x, 0, -1),
        "narrow": lambda x: torch.narrow(x, 2, 1, 2),
        "permute": lambda x: torch.permute(x, (2, 0, 1)),
        "select": lambda x: torch.select(x, 1, 0),
        "squeeze": lambda x: torch.squeeze(x[:1]),
        "swapaxes": lambda x: torch.swapaxes(x, 0, 2),
        "swapdims": lambda x: torch.swapdims(x, 0, 2),
        "t": lambda x: torch.t(x[0]),
        "T": lambda x: x[0].T,
        "H": lambda x: x[0].H,
        "mT": lambda x: x.mT,
        "mH": lambda x: x.mH,
        "transpose": lambda x: torch.transpose(x, 0, 1),
        "unbind": lambda x: torch.unbind(x, 0)[1],
        "unfold": lambda x: x.unfold(2, 2, 1),
        "unsqueeze": lambda x: torch.unsqueeze(x, 1),
        "view": lambda x: x.view(6, 4),
        "view_as": lambda x: x.view_as(torch.empty(4, 6)),
        "unflatten": lambda x: torch.unflatten(x, 2, (2, 2)),
        "split": lambda x: torch.split(x, 2, dim=2)[1],
        "chunk": lambda x: torch.chunk(x, 2, dim=2)[1],
        "tensor_split": lambda x: torch.tensor_split(x, 3, dim=2)[1],
        "hsplit": lambda x: torch.hsplit(x, [1])[1],
        "vsplit": lambda x: torch.vsplit(x, 2)[1],
        "dsplit": lambda x: torch.dsplit(x, 2)[1],
        # These three return a view when the layout allows it and a copy otherwise.
        "flatten (contiguous input)": lambda x: torch.flatten(x),
        "reshape (contiguous input)": lambda x: torch.reshape(x, (4, 6)),
        "reshape (transposed input)": lambda x: torch.reshape(x.mT, (4, 6)),
        "reshape_as (contiguous input)": lambda x: x.reshape_as(torch.empty(4, 6)),
        # For contrast: operations that always allocate.
        "clone": lambda x: torch.clone(x),
        "contiguous (transposed input)": lambda x: x.mT.contiguous(),
        "advanced indexing x[[0, 1]]": lambda x: x[[0, 1]],
        "boolean mask x[x > 5]": lambda x: x[x > 5],
        "flip": lambda x: torch.flip(x, (0,)),
        "repeat": lambda x: x.repeat(2, 1, 1),
    }


@demo("The list of view ops")
def view_ops_table() -> list[dict[str, Any]]:
    """Run every op the "Tensor Views" page lists and test whether it shares storage.

    The test is a write: change the result in place and look at the source.
    The last rows are common operations that are *not* views, for contrast.
    """
    rows = []
    for name, op in _view_ops().items():
        x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        before = x.clone()
        result = op(x)
        shares = _shares(result, x)
        # Write a single element, so the test changes exactly one storage slot
        # even for views whose elements overlap in memory (expand, unfold).
        result[(0,) * result.ndim] = -1.0
        rows.append(
            {
                "op": name,
                "result shape": tuple(result.shape),
                "shares storage": shares,
                "write shows in source": not torch.equal(x, before),
                "result is contiguous": result.is_contiguous(),
            }
        )
    # Complex tensors: real, imag and view_as_real are views onto the same pairs of floats.
    z = torch.complex(torch.ones(3), torch.zeros(3))
    for name, part in {
        "z.real": z.real,
        "z.imag": z.imag,
        "view_as_real(z)": torch.view_as_real(z),
    }.items():
        part.fill_(7.0)
        rows.append(
            {
                "op": name,
                "result shape": tuple(part.shape),
                "shares storage": _shares(part, z),
                "write shows in source": bool((z.real == 7).all() or (z.imag == 7).all()),
                "result is contiguous": part.is_contiguous(),
            }
        )
    return rows


@demo("The copying twins: view_copy, permute_copy and friends")
def copy_twins() -> list[dict[str, Any]]:
    """Each view op has a `*_copy` function that returns the same values in fresh memory.

    They exist for compilers and functional transforms, which want graphs free
    of aliasing, and are handy when you want "this view, but safe to mutate"
    in one call instead of `op(x).clone()`.
    """
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    z = torch.complex(torch.ones(2), torch.zeros(2))
    # Each entry pairs the copying function with the view op it mirrors.
    # alias_copy mirrors the identity view (a plain second reference to x).
    pairs = {
        "alias_copy": (torch.alias_copy(x), x),
        "as_strided_copy": (torch.as_strided_copy(x, (2, 2), (1, 2)), x.as_strided((2, 2), (1, 2))),
        "detach_copy": (torch.detach_copy(x), x.detach()),
        "diagonal_copy": (torch.diagonal_copy(x, dim1=1, dim2=2), x.diagonal(dim1=1, dim2=2)),
        "expand_copy": (torch.expand_copy(x[:, :1], (2, 3, 4)), x[:, :1].expand(2, 3, 4)),
        "narrow_copy": (torch.narrow_copy(x, 2, 1, 2), x.narrow(2, 1, 2)),
        "permute_copy": (torch.permute_copy(x, (2, 0, 1)), x.permute(2, 0, 1)),
        "select_copy": (torch.select_copy(x, 1, 0), x.select(1, 0)),
        "slice_copy": (torch.slice_copy(x, 2, 1, 4, 2), x[:, :, 1:4:2]),
        "squeeze_copy": (torch.squeeze_copy(x[:1]), x[:1].squeeze()),
        "t_copy": (torch.t_copy(x[0]), x[0].t()),
        "transpose_copy": (torch.transpose_copy(x, 0, 1), x.transpose(0, 1)),
        "unfold_copy": (torch.unfold_copy(x, 2, 2, 1), x.unfold(2, 2, 1)),
        "unsqueeze_copy": (torch.unsqueeze_copy(x, 1), x.unsqueeze(1)),
        "view_copy": (torch.view_copy(x, (6, 4)), x.view(6, 4)),
        "split_copy": (torch.split_copy(x, 2, dim=2)[1], x.split(2, dim=2)[1]),
        "split_with_sizes_copy": (
            torch.split_with_sizes_copy(x, [1, 3], dim=2)[1],
            x.split([1, 3], dim=2)[1],
        ),
        "unbind_copy": (torch.unbind_copy(x, 0)[1], x.unbind(0)[1]),
        "view_as_real_copy": (torch.view_as_real_copy(z), torch.view_as_real(z)),
    }
    rows = []
    for name, (copied, viewed) in pairs.items():
        source = z if name == "view_as_real_copy" else x
        rows.append(
            {
                "function": name,
                "same values as the view": torch.equal(copied, viewed),
                "view shares storage": _shares(viewed, source),
                "copy shares storage": _shares(copied, source),
            }
        )
    return rows


@demo("clone and detach")
def clone_detach() -> dict[str, Any]:
    """`clone` copies the data and stays in the autograd graph; `detach` does the opposite.

    Mixing them up gives either a silent aliasing bug (detach when you wanted a
    copy) or a gradient where you wanted none (clone when you wanted to cut the graph).
    """
    w = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = w.exp()  # exp keeps its output to compute the gradient later

    cloned = torch.clone(y)
    detached = torch.detach(y)
    both = y.detach().clone()  # the idiom for "an independent snapshot of the values"

    out = {
        "clone shares storage": _shares(cloned, y),
        "clone requires_grad": cloned.requires_grad,
        "clone grad_fn": type(cloned.grad_fn).__name__,
        "detach shares storage": _shares(detached, y),
        "detach requires_grad": detached.requires_grad,
        "detach().clone() shares storage": _shares(both, y),
        "detach().clone() requires_grad": both.requires_grad,
    }

    # Gradients flow back through clone as through an identity.
    (grad_through_clone,) = torch.autograd.grad(cloned.sum(), w, retain_graph=True)
    out["d clone(exp(w)).sum() / dw equals exp(w)"] = torch.allclose(grad_through_clone, y)

    # Writing into the detached tensor also overwrites y, whose old values
    # autograd needs. A version counter on the shared storage catches this.
    detached.zero_()
    out["y after detached.zero_()"] = y.tolist()
    try:
        y.sum().backward()
        out["backward after the write"] = "no error"
    except RuntimeError as err:
        out["backward after the write"] = str(err).split(";")[0]
    return out


@demo("UntypedStorage: the raw bytes")
def untyped_storage(count: int = 4) -> dict[str, Any]:
    """Look at a tensor's storage directly, and build tensors over an existing one.

    A storage is a resizable array of bytes with a device and nothing else: it
    has no dtype and no shape. The typed storages (`FloatStorage` and similar)
    are legacy; `untyped_storage()` is the supported accessor.
    """
    t = torch.arange(1, count + 1, dtype=torch.float32)
    storage = t.untyped_storage()
    as_bytes = storage.tolist()

    # set_ points an existing tensor header at a storage: here the same bytes
    # are read as int32, which shows the IEEE-754 bit patterns of the floats.
    bits = torch.empty(0, dtype=torch.int32).set_(storage)
    # With an offset, size and stride, set_ builds any strided view by hand.
    # The offset counts elements of the tensor's dtype, not bytes.
    every_other = torch.empty(0, dtype=torch.float32).set_(storage, 1, (count // 2,), (2,))

    fresh = torch.UntypedStorage(8)  # eight uninitialised bytes
    copy = storage.clone()
    return {
        "type": type(storage).__name__,
        "isinstance(storage, torch.UntypedStorage)": isinstance(storage, torch.UntypedStorage),
        "storage.nbytes()": storage.nbytes(),
        "len(storage) (bytes, not elements)": len(storage),
        "t.element_size()": t.element_size(),
        "storage.device": str(storage.device),
        "storage.data_ptr() == t.data_ptr()": storage.data_ptr() == t.data_ptr(),
        "storage.resizable()": storage.resizable(),
        # Four bytes per float32, least significant byte first on this machine.
        "first element as bytes": as_bytes[: t.element_size()],
        "same bytes read as int32": bits,
        "hex of 1.0f": hex(bits[0].item()),
        "set_(storage, 1, (count // 2,), (2,))": every_other,
        "shares storage with t": _shares(every_other, t),
        "torch.UntypedStorage(8).nbytes()": fresh.nbytes(),
        "storage.clone() is a new buffer": copy.data_ptr() != storage.data_ptr(),
    }
