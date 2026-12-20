"""Operations and the mask-matching rule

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


def masked_operations() -> dict[str, Any]:
    """Unary ops keep the mask; binary ops between MaskedTensors need equal masks.

    The rule is deliberately strict: if the masks differ there is no single
    obvious answer (union? intersection?), so PyTorch raises instead of
    guessing. Views apply to data and mask together.
    """
    data = torch.tensor([[1.0, -4.0, 9.0], [16.0, 0.25, -1.0]])
    mask = torch.tensor([[True, False, True], [True, True, False]])
    out: dict[str, Any] = {}
    with _quiet():
        a = masked_tensor(data, mask)
        # An equal mask in a different tensor object is fine; only values count.
        b = masked_tensor(data * 10, mask.clone())
        out |= {
            "a": _show(a),
            # sqrt(-4) would be nan, but that element is masked, so nothing shows.
            "a.sqrt()": _show(a.sqrt()),
            "torch.exp(a)": _show(torch.exp(a), 1),
            "a + b  (equal masks)": _show(a + b),
            "a > 1  (comparison: a masked bool tensor)": _show(a > 1),
            "a * 2  (a Python scalar)": _show(a * 2),
            # A plain tensor operand is accepted and takes a's mask.
            "a + torch.ones(2, 3)": _show(a + torch.ones(2, 3)),
            "a.select(0, 0)": _show(a.select(0, 0)),
            "a.t()": _show(a.t()),
            "a.reshape(3, 2)": _show(a.reshape(3, 2)),
        }
        try:
            a + masked_tensor(data, ~mask)
        except ValueError as err:
            out["a + masked_tensor(data, ~mask)"] = "ValueError: " + str(err).split(".")[0]
        c = masked_tensor(data.clone(), mask)
        c.mul_(b)
        out["c.mul_(b)  (in place)"] = _show(c)
        # Reductions documented for MaskedTensor that fail in this build:
        for name, call in {
            "a.norm()": lambda: a.norm(),
            "torch.median(a)": lambda: torch.median(a),
        }.items():
            try:
                out[name] = _show(call())
            except (TypeError, RuntimeError) as err:
                out[name] = f"{type(err).__name__}: " + str(err).splitlines()[0][:90]
        # The torch.masked function accepts a MaskedTensor as well.
        out["torch.masked.norm(a, 2.0, 1)"] = _show(torch.masked.norm(a, 2.0, 1))
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(masked_operations())
