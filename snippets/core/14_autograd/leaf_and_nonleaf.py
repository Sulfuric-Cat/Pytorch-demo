"""Leaf and non-leaf tensors

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import torch


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def leaf_and_nonleaf() -> dict[str, Any]:
    """Which tensors are leaves, which get a `.grad`, and how to change that.

    A leaf is a tensor that was not produced by a recorded operation. Only
    leaves that require grad keep their gradient after backward, because
    intermediate gradients are normally garbage the moment they are used.
    """
    data = torch.tensor([1.0, 2.0, 3.0])
    w = torch.tensor([0.5, -1.0, 2.0], requires_grad=True)
    hidden = w * data
    kept = hidden * 2
    # Ask for the gradient of an intermediate result before backward runs.
    kept.retain_grad()
    cut = kept.detach()
    loss = (kept**2).sum() + cut.sum()
    loss.backward()

    def describe(name: str, t: torch.Tensor) -> dict[str, Any]:
        with warnings.catch_warnings():
            # Reading .grad of a non-leaf warns; the None it returns is the point here.
            warnings.simplefilter("ignore")
            grad = t.grad
        return {
            "tensor": name,
            "requires_grad": t.requires_grad,
            "is_leaf": t.is_leaf,
            "grad_fn": t.grad_fn.name() if t.grad_fn is not None else None,
            "retains_grad": t.retains_grad,
            ".grad after backward": None if grad is None else str(grad.tolist()),
        }

    rows = [
        describe("data (plain tensor)", data),
        describe("w (requires_grad=True)", w),
        describe("hidden = w * data", hidden),
        describe("kept = hidden * 2, retain_grad()", kept),
        describe("cut = kept.detach()", cut),
        describe("loss", loss),
    ]

    # detach() returns a tensor that shares memory with the original.
    shares = cut.data_ptr() == kept.data_ptr()
    # detach_() cuts a tensor out of the graph in place: it becomes a leaf.
    branch = w * 2
    before = (branch.is_leaf, branch.requires_grad)
    branch.detach_()
    # requires_grad_() switches a leaf on or off in place, e.g. to freeze a layer.
    frozen = torch.ones(2, requires_grad=True).requires_grad_(False)
    return {
        "rows": rows,
        "facts": {
            "detach() shares memory with the original": shares,
            "(is_leaf, requires_grad) of w * 2": before,
            "... after detach_()": (branch.is_leaf, branch.requires_grad),
            "ones(2, requires_grad=True).requires_grad_(False).requires_grad": (
                frozen.requires_grad
            ),
        },
        "errors": {
            "integer tensor .requires_grad_()": _error(
                lambda: torch.tensor([1, 2]).requires_grad_()
            ),
            "(w * 2).requires_grad_(False)": _error(lambda: (w * 2).requires_grad_(False)),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(leaf_and_nonleaf())
