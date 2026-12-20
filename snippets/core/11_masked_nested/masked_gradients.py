"""Gradients that are truly masked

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


def masked_gradients(threshold: float = 0.0) -> dict[str, Any]:
    """`torch.where` hides a branch in the forward pass but not in the backward pass.

    y = where(x < threshold, exp(x), 1). For large x, exp(x) overflows to inf
    in the branch that was not chosen. Its gradient is 0 * inf = nan, and the
    nan lands in x.grad. With MaskedTensor the unused branch has no elements
    there, so no gradient is computed for them at all.
    """
    values = [-10.0, -5.0, 0.0, 5.0, 10.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
    x = torch.tensor(values, requires_grad=True)
    take_exp = x.detach() < threshold
    y = torch.where(take_exp, torch.exp(x), torch.ones_like(x))
    y.sum().backward()

    with _quiet():
        # Each branch is a MaskedTensor whose mask says where it is used.
        mx = masked_tensor(x.detach().clone(), take_exp, requires_grad=True)
        ones = masked_tensor(torch.ones(len(values)), ~take_exp, requires_grad=True)
        my = torch.where(take_exp, torch.exp(mx), ones)
        my.sum().backward()

        # The same difference for a mean: 0 ("no effect") versus -- ("no element").
        d = torch.tensor([1.0, 2.0, 3.0, 4.0])
        keep = torch.tensor([True, False, True, False])
        md = masked_tensor(d, keep, requires_grad=True)
        md.mean().backward()
        plain = d.clone().requires_grad_()
        (torch.where(keep, plain, 0.0).sum() / keep.sum()).backward()

        # as_masked_tensor keeps the link to a tensor that requires grad, so
        # the gradient reaches it; the gradient is itself a MaskedTensor.
        leaf = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        as_masked_tensor(leaf, torch.tensor([True, False, True])).sum().backward()
        return {
            "x": x.detach(),
            "branch taken: exp(x) where": take_exp,
            "plain where: x.grad": x.grad,
            "nan entries in x.grad": int(x.grad.isnan().sum()),
            "MaskedTensor: grad of the exp branch": _show(mx.grad, 5),
            "MaskedTensor: grad of the ones branch": _show(ones.grad),
            "mean of [1, --, 3, --]: plain grad": plain.grad,
            "mean of [1, --, 3, --]: MaskedTensor grad": _show(md.grad),
            "as_masked_tensor: grad reaching the plain leaf": _show(leaf.grad),
            "type(leaf.grad)": type(leaf.grad).__name__,
        }


if __name__ == "__main__":
    from pprint import pprint

    pprint(masked_gradients())
