"""torch.utils: swap_tensors, set_module, get_cpp_backtrace, PrivateUse1

From torch-tour core/38, Custom operators and `__torch_function__`. Runs on its own; needs torch.

Generated from src/torch_tour/core/t38_custom_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import inspect
import weakref
from typing import Any

import torch
from torch import nn
from torch.utils import backend_registration


def _error(err: BaseException, width: int = 220) -> str:
    lines = [line for line in str(err).strip().splitlines() if line.strip()]
    first = lines[0] if lines else ""
    return f"{type(err).__name__}: {first[:width]}"


class _Thing:
    """A class whose __module__ the demo changes on a copy."""


def utils_other(frames: int = 4) -> dict[str, Any]:
    """Small torch.utils helpers used by extension and backend authors."""
    a = torch.zeros(2)
    b = torch.ones(3, dtype=torch.float64)
    a.note = "set on a"
    identity = id(a)
    # swap_tensors exchanges everything (data, dtype, class, __dict__) while
    # each Python object keeps its identity: references to `a` see new contents.
    torch.utils.swap_tensors(a, b)
    swapped = {
        "a": a.tolist(),
        "a.dtype": str(a.dtype),
        "a is the same object": id(a) == identity,
        "note now on": "b" if getattr(b, "note", None) else "a",
    }

    # The use: replace a module's parameter in place, so optimizers and other
    # holders of the old object see the new values.
    layer = nn.Linear(2, 2)
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
    torch.utils.swap_tensors(layer.weight, nn.Parameter(torch.zeros(2, 2)))
    in_optimizer = optimizer.param_groups[0]["params"][0] is layer.weight

    held = torch.zeros(2)
    watcher = weakref.ref(held)
    try:
        torch.utils.swap_tensors(held, torch.ones(2))
        refused = "swapped"
    except RuntimeError as err:
        refused = _error(err)
    del watcher

    # set_module changes the module a class or function reports, which is
    # how torch makes torch._C classes print as torch.*. A copy is used so the
    # real class is left alone.
    thing = type("_Thing", (_Thing,), {})
    before = repr(thing)
    torch.utils.set_module(thing, "torch_tour.public")
    after = repr(thing)

    backtrace = torch.utils.get_cpp_backtrace(0, frames).strip().splitlines()

    # PrivateUse1 is the dispatch key reserved for an out-of-tree backend.
    # Renaming it and generating methods such as Tensor.my_device() change
    # torch for the rest of the process and cannot be undone, and they only
    # make sense once a C++ backend is registered. So they are described here,
    # not called.
    helpers = {
        fn.__name__: f"{fn.__name__}{inspect.signature(fn)}"
        for fn in (
            backend_registration.rename_privateuse1_backend,
            backend_registration.generate_methods_for_privateuse1_backend,
        )
    }
    return {
        "swap_tensors(a, b)": swapped,
        "optimizer still holds layer.weight": in_optimizer,
        "layer.weight after swapping in zeros": layer.weight.tolist(),
        "swap a tensor that has a weakref": refused,
        "repr before set_module": before,
        "repr after set_module": after,
        "get_cpp_backtrace (first frames)": [line[:90] for line in backtrace],
        "PrivateUse1 helpers (not called)": helpers,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(utils_other())
