"""Every function in torch.masked

From torch-tour core/11, Masked and nested tensors. Runs on its own; needs torch.

Generated from src/torch_tour/core/t11_masked_nested.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.masked import MaskedTensor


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


def masked_functions(dim: int = 1) -> list[dict[str, Any]]:
    """Run each torch.masked function on a plain tensor with `mask=`, along `dim`.

    These functions take ordinary tensors and return ordinary tensors. Row 1
    is fully masked: what the function returns there is its identity value
    (0 for sum, -inf for amax...) or NaN, and nothing marks it as empty. That
    is the difference from a MaskedTensor reduction, whose result is masked.
    """
    data = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [0.5, -1.0, 2.0, 9.0]])
    mask = torch.tensor(
        [[True, False, True, True], [False, False, False, False], [True, True, False, True]]
    )
    if dim == 0:
        data, mask = data.T.contiguous(), mask.T.contiguous()
    m = torch.masked
    calls = {
        "sum": lambda: m.sum(data, dim, mask=mask),
        "mean": lambda: m.mean(data, dim, mask=mask),
        "amax": lambda: m.amax(data, dim, mask=mask),
        "amin": lambda: m.amin(data, dim, mask=mask),
        "prod": lambda: m.prod(data, dim, mask=mask),
        # std and var default to the unbiased estimate (divide by count - 1).
        "std": lambda: m.std(data, dim, mask=mask),
        "var": lambda: m.var(data, dim, mask=mask),
        "median": lambda: m.median(data, dim, mask=mask),
        # argmax/argmin return a float tensor, and 0 for an empty row.
        "argmax": lambda: m.argmax(data, dim, mask=mask),
        "argmin": lambda: m.argmin(data, dim, mask=mask),
        "norm (ord=2)": lambda: m.norm(data, 2.0, dim, mask=mask),
        "logsumexp": lambda: m.logsumexp(data, dim, mask=mask),
        # The normalizations keep the shape: masked positions get 0
        # (softmax) or -inf (log_softmax), so they add nothing to the total.
        "softmax": lambda: m.softmax(data, dim, mask=mask),
        "log_softmax": lambda: m.log_softmax(data, dim, mask=mask),
        "softmin": lambda: m.softmin(data, dim, mask=mask),
        "normalize (ord=2)": lambda: m.normalize(data, 2.0, dim, mask=mask),
        # Scans carry the running value through masked positions.
        "cumsum": lambda: m.cumsum(data, dim, mask=mask),
        "cumprod": lambda: m.cumprod(data, dim, mask=mask),
        # logaddexp is elementwise; it takes one mask per operand.
        "logaddexp(data, data)": lambda: m.logaddexp(data, data, input_mask=mask, other_mask=mask),
    }
    rows = []
    for name, call in calls.items():
        result = call()
        empty = result.select(1 - dim, 1) if result.ndim == 2 else result[1]
        rows.append(
            {
                "function": f"torch.masked.{name}",
                "result shape": tuple(result.shape),
                "result dtype": str(result.dtype).removeprefix("torch."),
                "result": _show(result),
                "fully masked slice gives": _show(empty),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(masked_functions())
