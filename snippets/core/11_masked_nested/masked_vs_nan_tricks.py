"""Reductions: MaskedTensor versus NaN tricks and nan* functions

From torch-tour core/11, Masked and nested tensors. Runs on its own; needs torch.

Generated from src/torch_tour/core/t11_masked_nested.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch.masked import MaskedTensor, masked_tensor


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


def masked_vs_nan_tricks(
    empty_row: bool = True,
    garbage_under_mask: bool = True,
    real_nan: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Per-row sum, mean and max of masked data, computed four ways.

    The common workarounds encode "missing" in the data itself: as NaN (then
    use nansum / nanmean), or by multiplying with the mask. Toggle the three
    situations that break them: a row with nothing in it, garbage (NaN or inf)
    stored under the mask, and a genuine NaN among the specified values.
    """
    data, mask = _sample(3, 5, 0.6, seed)
    mask[0, :3] = True
    if empty_row:
        mask[1] = False
    if garbage_under_mask:
        # Padding and failed reads often leave NaN or inf behind the mask.
        mask[2, 0] = False
        data[2, 0] = torch.nan
        mask[0, 4] = False
        data[0, 4] = torch.inf
    if real_nan:
        # A specified NaN is a real result (a 0/0 upstream), not a hole.
        data[0, 1] = torch.nan
    count = mask.sum(dim=1)
    nan_filled = torch.where(mask, data, torch.nan)
    rows: list[dict[str, Any]] = []
    with _quiet():
        mt = masked_tensor(data, mask)
        rows.append(
            {
                "method": "MaskedTensor",
                "sum": _show(mt.sum(dim=1)),
                "mean": _show(mt.mean(dim=1)),
                "max": _show(mt.amax(dim=1)),
            }
        )
    rows.append(
        {
            "method": "torch.masked.* on a plain tensor + mask",
            "sum": _show(torch.masked.sum(data, 1, mask=mask)),
            "mean": _show(torch.masked.mean(data, 1, mask=mask)),
            "max": _show(torch.masked.amax(data, 1, mask=mask)),
        }
    )
    rows.append(
        {
            # nan* functions ignore every NaN, the hidden ones and the real ones
            # alike. There is no torch.nanmax; amax would return the NaN.
            "method": "NaN fill + nansum / nanmean",
            "sum": _show(torch.nansum(nan_filled, dim=1)),
            "mean": _show(torch.nanmean(nan_filled, dim=1)),
            "max": _show(torch.where(mask, data, -torch.inf).amax(dim=1)),
        }
    )
    rows.append(
        {
            # data * mask looks like it zeroes the holes, but nan * 0 and
            # inf * 0 are both nan: garbage under the mask leaks through.
            "method": "multiply by mask, divide by count",
            "sum": _show((data * mask).sum(dim=1)),
            "mean": _show((data * mask).sum(dim=1) / count),
            "max": _show((data * mask).amax(dim=1)),
        }
    )
    return {
        "data": data,
        "mask": mask,
        "table": rows,
        "torch.nanmedian(nan_filled, dim=1)": _show(torch.nanmedian(nan_filled, dim=1).values),
        "specified values per row": count,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(masked_vs_nan_tricks())
