"""vmap, autocast and dispatch-mode rules

From torch-tour core/38, Custom operators and `__torch_function__`. Runs on its own; needs torch.

Generated from src/torch_tour/core/t38_custom_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import itertools
import os
import warnings
from typing import Any

import torch
from torch import Tensor
from torch.utils._python_dispatch import TorchDispatchMode

# Operators live in one process-wide registry and cannot be redefined. Every
# demo run therefore uses a fresh namespace, so running a notebook cell twice
# defines new operators instead of failing with "already registered".
_RUN = itertools.count()


def _namespace(tag: str) -> str:
    return f"tour_{tag}_{os.getpid()}_{next(_RUN)}"


def more_registrations(batch: int = 4) -> dict[str, Any]:
    """register_vmap, register_autocast and register_torch_dispatch on one operator."""
    ns = _namespace("rules")

    @torch.library.custom_op(f"{ns}::scaled_mm", mutates_args=())
    def scaled_mm(a: Tensor, b: Tensor) -> Tensor:
        seen.append(a.dtype)
        return (a @ b) * 2

    scaled_mm.register_fake(lambda a, b: a.new_empty(*a.shape[:-1], b.shape[-1]))
    seen: list[torch.dtype] = []
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(batch, 2, 3, generator=generator)
    b = torch.randn(batch, 3, 4, generator=generator)
    expected = (a @ b) * 2

    # Without a rule vmap still works through a slow per-sample loop, and says so.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        looped = torch.vmap(scaled_mm)(a, b)
    fallback_warning = next((str(w.message) for w in caught), "no warning")

    calls: list[dict[str, Any]] = []

    # A vmap rule receives the batched tensors whole, plus which dimension of
    # each is the batch (None: not batched), and runs once for the batch.
    def batched(info: Any, in_dims: tuple[int | None, ...], a: Tensor, b: Tensor) -> Any:
        calls.append({"batch_size": info.batch_size, "in_dims": in_dims})
        a = a.movedim(in_dims[0], 0) if in_dims[0] is not None else a.unsqueeze(0)
        b = b.movedim(in_dims[1], 0) if in_dims[1] is not None else b.unsqueeze(0)
        return scaled_mm(a, b), 0

    scaled_mm.register_vmap(batched)
    with_rule = torch.vmap(scaled_mm)(a, b)
    shared = torch.vmap(scaled_mm, in_dims=(0, None))(a, b[0])

    # Under autocast an operator without a rule runs with float32 inputs (and
    # the matmul inside it is autocast on its own). A rule casts the inputs
    # first and runs the operator with autocast switched off.
    seen.clear()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        no_rule = scaled_mm(a[0], b[0]).dtype
    torch.library.register_autocast(scaled_mm, "cpu", torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        rule = scaled_mm(a[0], b[0]).dtype
    inputs_seen = [str(d) for d in seen]

    class Recorder(TorchDispatchMode):
        """Records every operator that reaches the Python dispatch key."""

        def __init__(self) -> None:
            super().__init__()
            self.seen: list[str] = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.seen.append(str(func))
            return func(*args, **(kwargs or {}))

    # Index outside the modes: inside, the indexing would be recorded too.
    a0, b0 = a[0], b[0]
    with Recorder() as plain:
        scaled_mm(a0, b0)

    # A rule for this operator under this mode replaces the mode's generic
    # handler, for this operator only.
    @scaled_mm.register_torch_dispatch(Recorder)
    def _(mode: Recorder, func: Any, types: Any, args: Any, kwargs: Any) -> Tensor:
        mode.seen.append(f"rule for {func}: inputs {[tuple(t.shape) for t in args]}")
        return func(*args, **kwargs)

    with Recorder() as ruled:
        scaled_mm(a0, b0)
    return {
        "vmap without a rule": torch.allclose(looped, expected, atol=1e-6),
        "vmap fallback warning": fallback_warning.split(". ")[0],
        "vmap with the rule": torch.allclose(with_rule, expected, atol=1e-6),
        "b shared across the batch": torch.allclose(shared, (a @ b[0]) * 2, atol=1e-6),
        "calls of the vmap rule": calls,
        "autocast bfloat16, no rule: output dtype": str(no_rule),
        "autocast bfloat16, with rule: output dtype": str(rule),
        "input dtypes the kernel saw (no rule, rule)": inputs_seen,
        "TorchDispatchMode saw": plain.seen,
        "with register_torch_dispatch": ruled.seen,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(more_registrations())
