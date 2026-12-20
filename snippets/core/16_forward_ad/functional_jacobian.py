"""autograd.functional.jacobian and its strategies

From torch-tour core/16, Forward-mode AD and the functional API. Runs on its own; needs torch.

Generated from src/torch_tour/core/t16_forward_ad.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import torch
import torch.autograd.forward_ad as fwAD
from torch.autograd import functional as AF


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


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


def _wave(x: torch.Tensor) -> torch.Tensor:
    """R³ -> R², the small example function of this topic."""
    return torch.stack([x[0] * x[1], x[1].sin() * x[2]])


def functional_jacobian(vectorize: bool = False, strategy: str = "reverse-mode") -> dict[str, Any]:
    """The Jacobian of f(x) = [x0·x1, sin(x1)·x2] and what the options change.

    By default `jacobian` loops over outputs in Python, one backward pass each.
    `vectorize=True` batches those passes with vmap, and only then may
    `strategy="forward-mode"` be chosen, which batches over inputs instead.
    """
    _load_forward_ad()
    x = torch.tensor([1.0, 2.0, 3.0])
    try:
        jacobian = AF.jacobian(_wave, x, vectorize=vectorize, strategy=strategy)
        note = "ok"
    except NotImplementedError as err:
        # Forward mode is only implemented on the vectorized path.
        jacobian = AF.jacobian(_wave, x)
        note = f"NotImplementedError: {err}"

    def constant(_x: torch.Tensor) -> torch.Tensor:
        return torch.ones(2)

    def two_args(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a * b.sum()

    blocks = AF.jacobian(two_args, (x, torch.ones(2)))
    graph = AF.jacobian(_wave, x, create_graph=True)
    return {
        "jacobian": jacobian,
        f"vectorize={vectorize}, strategy={strategy!r}": note,
        "analytic": torch.tensor([[x[1], x[0], 0.0], [0.0, x[1].cos() * x[2], x[1].sin()]]),
        # An output that does not depend on the input: zeros by default,
        # an error when strict=True (useful to catch a detached graph).
        "constant function": AF.jacobian(constant, x).tolist(),
        "constant function, strict=True": _error(lambda: AF.jacobian(constant, x, strict=True)),
        # Several inputs give one block per input.
        "two inputs (3,) and (2,): block shapes": [tuple(b.shape) for b in blocks],
        # create_graph=True makes the Jacobian itself differentiable.
        "create_graph=True: result has a grad_fn": graph.grad_fn is not None,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(functional_jacobian())
