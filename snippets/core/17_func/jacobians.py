"""jacrev or jacfwd: choose by the shape of the function

From torch-tour core/17, torch.func transforms. Runs on its own; needs torch.

Generated from src/torch_tour/core/t17_func.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from typing import Any

import torch
import torch.autograd.forward_ad as fwAD
from torch.func import jacfwd, jacrev


def _load_forward_ad() -> None:
    """Make torch load its forward-mode decompositions now, quietly.

    jvp, jacfwd and hessian use forward-mode AD. Its first use in a process
    triggers a lazy import through a deprecated internal path that prints a
    FutureWarning about torch.jit.script, unrelated to the code shown here.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with fwAD.dual_level():
            fwAD.make_dual(torch.zeros(1), torch.zeros(1))


def jacobians(inputs: int = 4, outputs: int = 12) -> dict[str, Any]:
    """The Jacobian of tanh(W·x) by reverse and by forward mode.

    Both are vmap over a product: jacrev runs one vjp per output, jacfwd one jvp
    per input. They return the same matrix; pick the one that needs fewer
    passes, so jacfwd for tall Jacobians (more outputs than inputs) and jacrev
    for wide ones.
    """
    _load_forward_ad()
    g = torch.Generator().manual_seed(0)
    w = torch.randn(outputs, inputs, generator=g)
    x = torch.randn(inputs, generator=g)

    def f(v: torch.Tensor) -> torch.Tensor:
        return torch.tanh(w @ v)

    def timed(fn: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, float]:
        start = time.perf_counter()
        result = fn()
        return result, (time.perf_counter() - start) * 1e3

    by_reverse, reverse_ms = timed(lambda: jacrev(f)(x))
    by_forward, forward_ms = timed(lambda: jacfwd(f)(x))
    # chunk_size bounds memory: only that many vjps are batched at a time.
    chunked = jacrev(f, chunk_size=2)(x)
    # A second-order composition: the Jacobian of the Jacobian.
    second = jacfwd(jacrev(f))(x)
    return {
        "jacobian": by_reverse,
        "shape (outputs, inputs)": tuple(by_reverse.shape),
        "jacrev and jacfwd agree": bool(torch.allclose(by_reverse, by_forward, atol=1e-6)),
        "jacrev(chunk_size=2) agrees": bool(torch.allclose(chunked, by_reverse, atol=1e-6)),
        "batched passes: jacrev (one per output)": outputs,
        "batched passes: jacfwd (one per input)": inputs,
        "the better fit for this shape": (
            "jacfwd" if inputs < outputs else "jacrev" if outputs < inputs else "either"
        ),
        "jacfwd(jacrev(f))(x).shape": tuple(second.shape),
        "milliseconds, one noisy call each": {
            "jacrev": round(reverse_ms, 2),
            "jacfwd": round(forward_ms, 2),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(jacobians())
