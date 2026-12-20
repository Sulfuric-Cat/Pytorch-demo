"""__torch_function__ on a Tensor subclass

From torch-tour core/38, Custom operators and `__torch_function__`. Runs on its own; needs torch.

Generated from src/torch_tour/core/t38_custom_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import Tensor
from torch import overrides as ov


class LoggingTensor(torch.Tensor):
    """A Tensor subclass that records the torch functions called on it."""

    calls: ClassVar[list[str]] = []

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        cls.calls.append(ov.resolve_name(func) or repr(func))
        # The default implementation runs the function and wraps tensor
        # results back into this subclass.
        return super().__torch_function__(func, types, args, kwargs or {})


class NestingTensor(torch.Tensor):
    """Records calls with their nesting depth, using redispatch_function."""

    calls: ClassVar[list[str]] = []
    depth = 0

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        name = ov.resolve_name(func) or getattr(func, "__name__", repr(func))
        cls.calls.append("  " * cls.depth + name)
        cls.depth += 1
        try:
            # Runs func one level down; its result is a plain Tensor, so code
            # after it inside func no longer sees a NestingTensor.
            return ov.redispatch_function(func, types, args, kwargs)
        finally:
            cls.depth -= 1


def scaled_mul(a: Tensor, b: Tensor) -> Tensor:
    if ov.has_torch_function((a, b)):
        return ov.handle_torch_function(scaled_mul, (a, b), a, b)
    return a * b + 1


def tensor_subclass() -> dict[str, Any]:
    """Which calls a subclass sees, what type comes back, and redispatch_function."""
    # The log is a class attribute; start empty so a re-run shows one run only.
    LoggingTensor.calls = []
    # as_subclass reuses the data and changes only the Python type.
    t = torch.tensor([1.0, -2.0, 3.0]).as_subclass(LoggingTensor)
    result = (t * 2).relu().sum()
    logged = list(LoggingTensor.calls)

    NestingTensor.calls = []
    # scaled_mul is a user function that opts in with handle_torch_function,
    # so the subclass sees it as one call before the operators inside it.
    a = torch.tensor([3.0]).as_subclass(NestingTensor)
    b = torch.tensor([4.0]).as_subclass(NestingTensor)
    nested = scaled_mul(a, b)
    return {
        "calls seen by LoggingTensor": logged,
        "type of the result": type(result).__name__,
        "value": result.item(),
        "calls seen by NestingTensor (indented = inside)": list(NestingTensor.calls),
        "scaled_mul result type": type(nested).__name__,
        "scaled_mul value": nested.tolist(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(tensor_subclass())
