"""Dual tensors: a value and a direction travelling together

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


def dual_numbers(direction: int = 0) -> dict[str, Any]:
    """Compute a Jacobian-vector product with `torch.autograd.forward_ad`.

    A dual tensor carries a primal (the value) and a tangent (how the value
    changes along a chosen input direction). Every operation updates both, so
    the tangent of the output is J·v: one forward pass, no graph, no backward.
    The function is f(x) = [x0·x1, sin(x1)·x2].
    """
    _load_forward_ad()
    x = torch.tensor([1.0, 2.0, 3.0])
    v = torch.zeros(3)
    # A one-hot direction picks one column of the Jacobian.
    v[direction] = 1.0

    # Tangents only exist inside a level; leaving it clears them, so a tangent
    # can never leak into a later, unrelated computation.
    with fwAD.dual_level():
        dual = fwAD.make_dual(x, v)
        out = _wave(dual)
        unpacked = fwAD.unpack_dual(out)
        inside = {
            "repr of the dual input": repr(dual),
            "type(unpack_dual(out))": type(unpacked).__name__,
            "primal = f(x)": unpacked.primal,
            "tangent = J·v": unpacked.tangent,
            # UnpackedDualTensor is a namedtuple, so it also unpacks
            # positionally: primal, tangent = fwAD.unpack_dual(out)
            "isinstance(unpacked, UnpackedDualTensor)": isinstance(
                unpacked, fwAD.UnpackedDualTensor
            ),
            "it is a (primal, tangent) tuple": isinstance(unpacked, tuple) and len(unpacked) == 2,
            "unpack_dual of a plain tensor: tangent": fwAD.unpack_dual(x).tangent,
            # The primal of the dual is a view of x, not a copy.
            "dual shares memory with x": fwAD.unpack_dual(dual).primal.data_ptr() == x.data_ptr(),
            "a second dual_level() inside the first": _error(lambda: fwAD.dual_level().__enter__()),
            "tangent of the wrong shape": _error(lambda: fwAD.make_dual(x, torch.ones(2))),
            "integer primal": _error(
                lambda: fwAD.make_dual(torch.tensor([1, 2]), torch.tensor([1, 2]))
            ),
        }
    after = fwAD.unpack_dual(out).tangent

    # The context manager is a pair of functions underneath. Use them only when
    # a `with` block is impossible, and always exit in a finally.
    level = fwAD.enter_dual_level()
    try:
        by_hand = fwAD.unpack_dual(_wave(fwAD.make_dual(x, v))).tangent
    finally:
        fwAD.exit_dual_level(level=level)

    jacobian = AF.jacobian(_wave, x)
    return {
        **inside,
        "tangent of `out` after the level closed": after,
        "enter_dual_level() returned level": level,
        "tangent via enter/exit_dual_level": by_hand,
        "column of the reverse-mode Jacobian": jacobian[:, direction],
        "make_dual outside any level": _error(lambda: fwAD.make_dual(x, v)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(dual_numbers())
