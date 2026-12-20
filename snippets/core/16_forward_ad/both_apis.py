"""The same Jacobian from autograd.functional and from torch.func

From torch-tour core/16, Forward-mode AD and the functional API. Runs on its own; needs torch.

Generated from src/torch_tour/core/t16_forward_ad.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from typing import Any

import torch
import torch.autograd.forward_ad as fwAD
from torch.autograd import functional as AF


def _load_forward_ad() -> None:
    """Make torch load its forward-mode decompositions now, quietly.

    The first dual tensor of a process triggers a lazy import that goes through
    a deprecated internal path and prints a FutureWarning about torch.jit.script.
    It has nothing to do with the code in these demos, so it is absorbed here.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with fwAD.dual_level():
            fwAD.make_dual(torch.zeros(1), torch.zeros(1))


def both_apis(n: int = 16) -> dict[str, Any]:
    """`torch.autograd.functional` next to its successor, `torch.func`.

    The docstrings of `functional.jacobian` and `functional.hessian` say: please
    consider `torch.func.jacrev`, `jacfwd` and `hessian` instead. Those compose
    with vmap and are vectorized throughout. The results are the same; the
    timings are printed for curiosity only and vary from run to run.
    """
    _load_forward_ad()
    g = torch.Generator().manual_seed(0)
    w = torch.randn(n, n, generator=g) / n**0.5
    x = torch.randn(n, generator=g)

    def f(inp: torch.Tensor) -> torch.Tensor:
        return torch.tanh(w @ inp)

    def scalar(inp: torch.Tensor) -> torch.Tensor:
        return f(inp).pow(2).sum()

    def timed(fn: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, float]:
        # A single call each: enough to show the order of magnitude, far too
        # little to rank the methods on a shared machine.
        start = time.perf_counter()
        result = fn()
        return result, (time.perf_counter() - start) * 1e3

    # jacrev batches backward passes over outputs, jacfwd batches forward
    # passes over inputs; for a square Jacobian like this one either will do.
    calls = {
        "autograd.functional.jacobian (Python loop)": lambda: AF.jacobian(f, x),
        "autograd.functional.jacobian(vectorize=True)": lambda: AF.jacobian(f, x, vectorize=True),
        "torch.func.jacrev": lambda: torch.func.jacrev(f)(x),
        "torch.func.jacfwd": lambda: torch.func.jacfwd(f)(x),
    }
    results = {name: timed(fn) for name, fn in calls.items()}
    reference = results["autograd.functional.jacobian (Python loop)"][0]
    hess_old, hess_old_ms = timed(lambda: AF.hessian(scalar, x))
    hess_new, hess_new_ms = timed(lambda: torch.func.hessian(scalar)(x))
    return {
        "jacobian": reference,
        "all four Jacobians agree": all(
            torch.allclose(result, reference, atol=1e-5) for result, _ in results.values()
        ),
        "the two Hessians agree": bool(torch.allclose(hess_old, hess_new, atol=1e-4)),
        "milliseconds (noisy, do not compare closely)": {
            **{name: round(ms, 2) for name, (_, ms) in results.items()},
            "autograd.functional.hessian": round(hess_old_ms, 2),
            "torch.func.hessian": round(hess_new_ms, 2),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(both_apis())
