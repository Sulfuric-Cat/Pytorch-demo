"""Which functions can be overridden

From torch-tour core/38, Custom operators and `__torch_function__`. Runs on its own; needs torch.

Generated from src/torch_tour/core/t38_custom_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import inspect
from typing import Any

import torch
from torch import nn
from torch import overrides as ov


def override_registry(top: int = 12) -> dict[str, Any]:
    """The lists torch.overrides keeps, and its helpers for naming functions."""
    overridable = ov.get_overridable_functions()
    per_namespace: dict[str, int] = {}
    for space, funcs in overridable.items():
        # Keys are modules and classes, and also one key per Tensor property
        # (T, H, grad, ...); the properties are counted together.
        if inspect.ismodule(space) or inspect.isclass(space):
            name = space.__name__
        else:
            name = "Tensor properties"
        per_namespace[name] = per_namespace.get(name, 0) + len(funcs)
    largest = dict(sorted(per_namespace.items(), key=lambda kv: -kv[1])[:top])
    ignored = sorted(name for f in ov.get_ignored_functions() if (name := ov.resolve_name(f)))
    testing = ov.get_testing_overrides()
    dummy = testing[torch.add]
    return {
        "overridable functions per namespace (largest)": largest,
        "overridable in total": sum(per_namespace.values()),
        # Ignored functions do not dispatch to __torch_function__, mostly
        # because they take no tensors (for example torch.set_num_threads).
        "ignored functions": len(ignored),
        "some ignored functions": ignored[:8],
        "get_testing_overrides: entries": len(testing),
        "dummy for torch.add: signature": str(inspect.signature(dummy)),
        "dummy for torch.add(1, 2) returns": dummy(1, 2),
        "resolve_name": {
            "torch.add": ov.resolve_name(torch.add),
            "torch.Tensor.add": ov.resolve_name(torch.Tensor.add),
            "F.relu": ov.resolve_name(nn.functional.relu),
            "Tensor.shape getter": ov.resolve_name(torch.Tensor.shape.__get__),
        },
        "is_tensor_method_or_property": {
            "torch.Tensor.add": ov.is_tensor_method_or_property(torch.Tensor.add),
            "torch.add": ov.is_tensor_method_or_property(torch.add),
            "Tensor.shape.__get__": ov.is_tensor_method_or_property(torch.Tensor.shape.__get__),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(override_registry())
