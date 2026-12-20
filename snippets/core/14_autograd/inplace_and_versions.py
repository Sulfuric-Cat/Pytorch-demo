"""In-place operations and version counters

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.autograd import graph as autograd_graph


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def inplace_and_versions() -> dict[str, Any]:
    """Reproduce "modified by an inplace operation" and read it.

    Every tensor counts its in-place changes in `_version`. A node remembers the
    version of each tensor it saved; if the number differs at backward time the
    saved value is no longer the one the forward pass used, and the engine stops
    rather than return a wrong gradient.
    """
    a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    b = a.exp()
    versions = {"b._version after exp": b._version}
    # exp's derivative is its own output, so ExpBackward0 saved `b`.
    b.add_(1)
    versions["b._version after b.add_(1)"] = b._version
    broken = _error(lambda: b.sum().backward())

    # The fix is to not overwrite what backward needs: use an out-of-place op.
    b = a.exp()
    (b + 1).sum().backward()
    fixed = a.grad.clone()

    # Not every in-place op is a problem: add's derivative does not use its
    # inputs, so nothing saved changes and backward works.
    c = a * 2
    d = c + 1
    c.add_(5)
    harmless = _error(lambda: d.sum().backward())

    # A detached tensor shares both memory and the version counter.
    e = a.exp()
    e.detach().zero_()
    through_detach = _error(lambda: e.sum().backward())

    # increment_version marks a tensor as changed by hand, for code that
    # writes into its memory behind torch's back (e.g. through a NumPy view).
    t = torch.zeros(2)
    autograd_graph.increment_version(t)

    # This context clones a saved tensor the moment it is about to be
    # overwritten, trading memory for the freedom to mutate.
    a.grad = None
    with autograd_graph.allow_mutation_on_saved_tensors():
        f = a.clone()
        out = (f**2).sum()
        f.sin_()
        out.backward()
    return {
        "versions": versions,
        "backward after overwriting a saved tensor": broken,
        "gradient with the out-of-place fix": fixed,
        "in-place on a tensor no node saved": harmless,
        "in-place through .detach()": through_detach,
        "in-place on a leaf that requires grad": _error(lambda: a.add_(1)),
        "zeros(2)._version after increment_version": t._version,
        "gradient under allow_mutation_on_saved_tensors (2a)": a.grad,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(inplace_and_versions())
