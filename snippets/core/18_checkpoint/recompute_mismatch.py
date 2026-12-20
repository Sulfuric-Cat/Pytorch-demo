"""When the recomputation differs: the determinism check and debug mode

From torch-tour core/18, Gradient checkpointing. Runs on its own; needs torch.

Generated from src/torch_tour/core/t18_checkpoint.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_debug_enabled


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def recompute_mismatch(debug: bool = False, lines: int = 14) -> dict[str, Any]:
    """A function that behaves differently the second time it runs.

    Checkpointing is only correct if the recomputation repeats the forward pass.
    The built-in check compares shapes, dtypes and devices of the recomputed
    tensors, nothing more: a different shape raises `CheckpointError`, different
    values of the same shape go through and give a wrong gradient.
    """
    x = torch.randn(2, 3, generator=torch.Generator().manual_seed(0), requires_grad=True)
    state = {"calls": 0}

    def other_shape(inp: torch.Tensor) -> torch.Tensor:
        state["calls"] += 1
        # Stands for any dependence on global state: a flag, a counter, a cache.
        source = inp if state["calls"] == 1 else inp[:1]
        return source.exp().sin()

    def other_values(inp: torch.Tensor) -> torch.Tensor:
        state["calls"] += 1
        scale = 1.0 if state["calls"] == 1 else 2.0
        return (inp * scale).exp().sin()

    def backward_of(fn: Callable[[torch.Tensor], torch.Tensor]) -> str:
        state["calls"] = 0
        x.grad = None
        # The context overrides the debug= argument of every checkpoint inside.
        # Debug mode captures native stack traces, and the unwinder may warn
        # about frames it cannot read; that noise is not part of the lesson.
        with warnings.catch_warnings(), set_checkpoint_debug_enabled(debug):
            warnings.simplefilter("ignore", UserWarning)
            out = checkpoint(fn, x, use_reentrant=False)
            return _error(lambda: out.sum().backward())

    shape_error = backward_of(other_shape)
    silent = backward_of(other_values)
    wrong = x.grad.clone()
    (right,) = torch.autograd.grad((x.exp().sin()).sum(), x)
    shown = shape_error.splitlines()
    return {
        "different shape": "\n".join(shown[:lines]),
        "lines in the full message": len(shown),
        # Debug mode records every operator of both runs with its stack trace.
        "message lists the operators of both runs": "aten.exp" in shape_error,
        "different values, same shape": silent,
        "gradient is right in that case": bool(torch.allclose(wrong, right)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(recompute_mismatch())
