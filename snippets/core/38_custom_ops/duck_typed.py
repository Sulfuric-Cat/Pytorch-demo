"""__torch_function__ on a duck type

From torch-tour core/38, Custom operators and `__torch_function__`. Runs on its own; needs torch.

Generated from src/torch_tour/core/t38_custom_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import torch
from torch import overrides as ov


def _error(err: BaseException, width: int = 220) -> str:
    lines = [line for line in str(err).strip().splitlines() if line.strip()]
    first = lines[0] if lines else ""
    return f"{type(err).__name__}: {first[:width]}"


class Interval:
    """A duck type: an interval [lo, hi] per element, not a Tensor subclass."""

    handled: ClassVar[dict[Callable[..., Any], Callable[..., Any]]] = {}

    def __init__(self, lo: Any, hi: Any) -> None:
        self.lo = torch.as_tensor(lo, dtype=torch.float32)
        self.hi = torch.as_tensor(hi, dtype=torch.float32)

    def __repr__(self) -> str:
        return f"Interval(lo={self.lo.tolist()}, hi={self.hi.tolist()})"

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        # Return NotImplemented for anything unknown, so torch can try the
        # other arguments' handlers and then raise a clear TypeError.
        if func not in cls.handled:
            return NotImplemented
        return cls.handled[func](*args, **(kwargs or {}))


def _implements(func: Callable[..., Any]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def register(impl: Callable[..., Any]) -> Callable[..., Any]:
        Interval.handled[func] = impl
        return impl

    return register


def _as_interval(value: Any) -> Interval:
    return value if isinstance(value, Interval) else Interval(value, value)


@_implements(torch.add)
def _interval_add(a: Any, b: Any, alpha: float = 1) -> Interval:
    a, b = _as_interval(a), _as_interval(b)
    return Interval(a.lo + alpha * b.lo, a.hi + alpha * b.hi)


@_implements(torch.exp)
def _interval_exp(a: Interval) -> Interval:
    # exp is increasing, so the bounds map to bounds.
    return Interval(a.lo.exp(), a.hi.exp())


def softplus_shift(x: Any, shift: float = 1.0) -> Any:
    """A library function that supports __torch_function__ the explicit way."""
    if ov.has_torch_function((x,)):
        return ov.handle_torch_function(softplus_shift, (x,), x, shift=shift)
    return torch.log1p(torch.exp(x)) + shift


@_implements(softplus_shift)
def _interval_softplus(x: Interval, shift: float = 1.0) -> Interval:
    return Interval(torch.log1p(x.lo.exp()) + shift, torch.log1p(x.hi.exp()) + shift)


# The decorator form: the dispatcher function returns the arguments to check.
@ov.wrap_torch_function(lambda x, k=3: (x,))
def odd_power(x: Any, k: int = 3) -> Any:
    """x ** k for odd k, which keeps the order of the bounds."""
    return x**k


@_implements(odd_power)
def _interval_odd_power(x: Interval, k: int = 3) -> Interval:
    return Interval(x.lo**k, x.hi**k)


def duck_typed(lo: float = 0.0, width: float = 1.0) -> dict[str, Any]:
    """An Interval class that torch functions accept, without being a Tensor."""
    interval = Interval([lo, lo - 1.0], [lo + width, lo - 1.0 + width])
    try:
        torch.sin(interval)
        unsupported = "ran"
    except TypeError as err:
        unsupported = _error(err, 160)
    return {
        "torch.add(interval, 10)": repr(torch.add(interval, torch.tensor(10.0))),
        "torch.exp(interval)": repr(torch.exp(interval)),
        "torch.sin(interval): not handled": unsupported,
        "softplus_shift(interval) via handle_torch_function": repr(softplus_shift(interval)),
        "softplus_shift(tensor): normal path": softplus_shift(torch.zeros(2)).tolist(),
        "odd_power(interval) via wrap_torch_function": repr(odd_power(interval)),
        "odd_power(tensor)": odd_power(torch.tensor([2.0])).tolist(),
        "has_torch_function((interval,))": ov.has_torch_function((interval,)),
        "has_torch_function((tensor,))": ov.has_torch_function((torch.ones(1),)),
        # "Tensor-like" means: a Tensor, or any type with __torch_function__.
        "is_tensor_like(interval)": ov.is_tensor_like(interval),
        "is_tensor_like(3.0)": ov.is_tensor_like(3.0),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(duck_typed())
