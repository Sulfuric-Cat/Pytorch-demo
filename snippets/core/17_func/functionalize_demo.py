"""functionalize: removing mutation

From torch-tour core/17, torch.func transforms. Runs on its own; needs torch.

Generated from src/torch_tour/core/t17_func.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.func import functionalize


def functionalize_demo(remove: str = "mutations") -> dict[str, Any]:
    """Rewrite a function that mutates tensors into one that does not.

    Transforms and compilers reason about pure functions. `functionalize`
    replaces every in-place operation by its out-of-place twin and re-derives
    the views that depended on it. The traced programs before and after show
    exactly what changed.
    """
    from torch.fx.experimental.proxy_tensor import make_fx

    def f(a: torch.Tensor) -> torch.Tensor:
        b = a.clone()
        view = b.view(-1)
        # Writing through the view changes `b` as well.
        view.add_(1)
        return b * 2

    def mutates_input(a: torch.Tensor) -> torch.Tensor:
        a.add_(1)
        return a.sin()

    example = torch.zeros(2, 2)
    before = make_fx(f)(example).code.strip()
    after = make_fx(functionalize(f, remove=remove))(example).code.strip()
    seen = torch.zeros(2)
    out = functionalize(mutates_input)(seen)
    return {
        "before": before,
        "after": after,
        "add_ in the program before / after": ("add_" in before, "add_" in after),
        # "mutations_and_views" also turns view into view_copy, for backends
        # that have no notion of aliasing at all.
        "view_copy in the program after": "view_copy" in after,
        "same result": bool(torch.equal(functionalize(f, remove=remove)(example), f(example))),
        # A mutation of an input is still visible to the caller: it is
        # applied once, at the end, by copying the new value back.
        "input after functionalize(mutates_input)(zeros)": seen,
        "its output": out,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(functionalize_demo())
