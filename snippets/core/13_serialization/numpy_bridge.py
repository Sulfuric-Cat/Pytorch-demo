"""NumPy interop: what is shared and what is copied

From torch-tour core/13, Serialization and interop. Runs on its own; needs numpy, torch.

Generated from src/torch_tour/core/t13_serialization.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import torch


def _error(err: Exception, limit: int = 110) -> str:
    """The first line of an error message, prefixed with its type."""
    first = str(err).strip().splitlines()[0] if str(err).strip() else ""
    return f"{type(err).__name__}: {first[:limit]}"


def numpy_bridge() -> list[dict[str, Any]]:
    """Each way between NumPy and torch, and whether the two sides share memory.

    Sharing is the default wherever no conversion is needed (same dtype,
    CPU, compatible strides). A copy happens when you ask for one or when the
    layout or dtype must change.
    """
    rows: list[dict[str, Any]] = []

    def row(call: str, result: Any, shares: bool | None, note: str = "") -> None:
        dtype = getattr(result, "dtype", "")
        rows.append(
            {"call": call, "shares memory": shares, "result dtype": str(dtype), "note": note}
        )

    a = np.ones(3)  # float64, NumPy's default
    t = torch.from_numpy(a)
    row("torch.from_numpy(a)", t, t.data_ptr() == a.ctypes.data, "keeps float64")
    c = torch.tensor(a)
    row("torch.tensor(a)", c, c.data_ptr() == a.ctypes.data, "always copies")
    s = torch.as_tensor(a)
    row("torch.as_tensor(a)", s, s.data_ptr() == a.ctypes.data, "copies only if it must")
    f = torch.as_tensor(a, dtype=torch.float32)
    row(
        "torch.as_tensor(a, dtype=float32)",
        f,
        f.data_ptr() == a.ctypes.data,
        "a dtype change copies",
    )

    x = torch.arange(3.0)
    n = x.numpy()
    row("x.numpy()", n, n.ctypes.data == x.data_ptr())
    viewed = np.asarray(x)
    row("np.asarray(x)", viewed, viewed.ctypes.data == x.data_ptr(), "through x.__array__()")
    with warnings.catch_warnings():
        # NumPy 2 warns because Tensor.__array__ has no `copy` parameter yet.
        warnings.simplefilter("ignore", DeprecationWarning)
        copied = np.array(x)
    row("np.array(x)", copied, copied.ctypes.data == x.data_ptr(), "copies (DeprecationWarning)")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            np.array(x, copy=False)
    except ValueError as err:
        # NumPy cannot ask __array__ for a guaranteed view, so it refuses.
        row("np.array(x, copy=False)", None, None, _error(err, 50))
    arr = x.__array__()
    row("x.__array__()", arr, arr.ctypes.data == x.data_ptr())

    grad = torch.ones(2, requires_grad=True)
    try:
        grad.numpy()
    except RuntimeError as err:
        row("x.numpy() on a tensor that requires grad", None, None, _error(err, 50))
    forced = grad.numpy(force=True)
    row(
        "x.numpy(force=True)",
        forced,
        forced.ctypes.data == grad.data_ptr(),
        "detaches; copies only off the CPU",
    )

    reversed_ = np.arange(4.0)[::-1]
    try:
        torch.from_numpy(reversed_)
    except ValueError as err:
        row("torch.from_numpy(a[::-1])", None, None, _error(err, 50))
    fixed = torch.from_numpy(reversed_.copy())
    row("torch.from_numpy(a[::-1].copy())", fixed, False, "negative strides need a copy")

    mixed = np.float64(2.0) * torch.ones(2)
    row("np.float64(2.0) * torch.ones(2)", mixed, None, f"returns a {type(mixed).__name__}")
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(numpy_bridge())
