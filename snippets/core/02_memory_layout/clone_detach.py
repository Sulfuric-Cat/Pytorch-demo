"""clone and detach

From torch-tour core/02, Storage, views, strides and memory layout. Runs on its own; needs torch.

Generated from src/torch_tour/core/t02_memory_layout.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _shares(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when both tensors are headers over the same storage."""
    # Comparing the storages' addresses is the public way to ask this question.
    # `a.data_ptr()` would not do: a slice starts at a different address although
    # it lives in the same buffer.
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def clone_detach() -> dict[str, Any]:
    """`clone` copies the data and stays in the autograd graph; `detach` does the opposite.

    Mixing them up gives either a silent aliasing bug (detach when you wanted a
    copy) or a gradient where you wanted none (clone when you wanted to cut the graph).
    """
    w = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = w.exp()  # exp keeps its output to compute the gradient later

    cloned = torch.clone(y)
    detached = torch.detach(y)
    both = y.detach().clone()  # the idiom for "an independent snapshot of the values"

    out = {
        "clone shares storage": _shares(cloned, y),
        "clone requires_grad": cloned.requires_grad,
        "clone grad_fn": type(cloned.grad_fn).__name__,
        "detach shares storage": _shares(detached, y),
        "detach requires_grad": detached.requires_grad,
        "detach().clone() shares storage": _shares(both, y),
        "detach().clone() requires_grad": both.requires_grad,
    }

    # Gradients flow back through clone as through an identity.
    (grad_through_clone,) = torch.autograd.grad(cloned.sum(), w, retain_graph=True)
    out["d clone(exp(w)).sum() / dw equals exp(w)"] = torch.allclose(grad_through_clone, y)

    # Writing into the detached tensor also overwrites y, whose old values
    # autograd needs. A version counter on the shared storage catches this.
    detached.zero_()
    out["y after detached.zero_()"] = y.tolist()
    try:
        y.sum().backward()
        out["backward after the write"] = "no error"
    except RuntimeError as err:
        out["backward after the write"] = str(err).split(";")[0]
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(clone_detach())
