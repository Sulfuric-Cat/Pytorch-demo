"""MaskedTensor: data plus a mask

From torch-tour core/11, Masked and nested tensors. Runs on its own; needs torch.

Generated from src/torch_tour/core/t11_masked_nested.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch.masked import MaskedTensor, as_masked_tensor, masked_tensor


@contextmanager
def _quiet() -> Iterator[None]:
    """Mute the prototype warnings of torch.masked and strided nested tensors.

    MaskedTensor warns on every construction, and every operation constructs
    a new one, so a single demo would print dozens of identical lines. The
    warning filters are restored on exit.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*prototype stage.*", category=UserWarning)
        warnings.filterwarnings("ignore", message=".*not recommended to create a MaskedTensor.*")
        # Unsupported ops warn before they raise; the demos report the error itself.
        warnings.filterwarnings("ignore", message=".*not implemented in __torch_dispatch__.*")
        yield


def _show(value: Any, digits: int = 3) -> str:
    """A MaskedTensor (or tensor) as one line, with "--" where the mask is False."""
    if isinstance(value, MaskedTensor):
        data, mask = value.get_data(), value.get_mask()
    else:
        data, mask = torch.as_tensor(value), None

    def fmt(x: torch.Tensor, m: torch.Tensor | None) -> Any:
        if x.ndim:
            return [fmt(x[i], None if m is None else m[i]) for i in range(x.shape[0])]
        if m is not None and not bool(m):
            return "--"
        if x.dtype == torch.bool:
            return bool(x)
        number = float(x)
        return round(number, digits) if number == number else float("nan")

    return str(fmt(data.detach(), None if mask is None else mask)).replace("'", "")


def _sample(rows: int, cols: int, keep: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    data = torch.randn(rows, cols, generator=g).mul(3).round()
    mask = torch.rand(rows, cols, generator=g) < keep
    return data, mask


def masked_basics(keep: float = 0.6, seed: int = 0) -> dict[str, Any]:
    """Build a MaskedTensor, look inside it, and reduce it.

    A MaskedTensor is a tensor subclass holding two tensors of the same shape:
    the data and a boolean mask. True means "specified", False means "this
    element does not exist". Reductions skip the unspecified elements.
    """
    data, mask = _sample(3, 5, keep, seed)
    with _quiet():
        mt = masked_tensor(data, mask)
        # as_masked_tensor keeps autograd history (see the gradient demo);
        # masked_tensor makes a new leaf. Both copy data and mask.
        kept = as_masked_tensor(data, mask)
        copied = data[0, 0].item()
        data[0, 0] = 99.0
        return {
            "data": data,
            "mask": mask,
            "masked_tensor(data, mask)": _show(mt),
            "type": type(mt).__name__,
            # It is a real torch.Tensor subclass, so torch functions dispatch to it.
            "isinstance(mt, torch.Tensor)": isinstance(mt, torch.Tensor),
            "is_masked_tensor(mt), is_masked_tensor(data)": (
                torch.masked.is_masked_tensor(mt),
                torch.masked.is_masked_tensor(data),
            ),
            "mt.get_data()[0, 0] after data[0, 0] = 99": float(mt.get_data()[0, 0]),
            "value before the write": copied,
            "as_masked_tensor shares memory with data": kept.get_data().data_ptr()
            == data.data_ptr(),
            # to_tensor fills the holes with a value of your choice: the way
            # back to a plain tensor for code that does not know masks.
            "mt.to_tensor(0)": mt.to_tensor(0.0),
            "mt.sum()": _show(mt.sum()),
            "data.sum()  (counts the hidden values too)": float(data.sum()),
            "mt.sum(dim=1)": _show(mt.sum(dim=1)),
            "mt.mean(dim=1)": _show(mt.mean(dim=1)),
            "mt.amax(dim=0)": _show(mt.amax(dim=0)),
            # The mask of a reduction says which results had any input at all.
            "mt.sum(dim=1).get_mask()": mt.sum(dim=1).get_mask(),
        }


if __name__ == "__main__":
    from pprint import pprint

    pprint(masked_basics())
