"""Aliases: torch.nn names are re-exports

From torch-tour core/19, Module anatomy, containers and hooks. Runs on its own; needs torch.

Generated from src/torch_tour/core/t19_module.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

from torch import nn


def aliases() -> dict[str, Any]:
    """`nn.Linear` and `nn.modules.linear.Linear` are the same object.

    The docs list both spellings. Error messages, `repr(type(layer))` and
    pickled checkpoints use the long one, which is why it is worth recognising.
    """
    # `is` and not `==`: the claim is that there is one class object with two names.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pairs = {
            "nn.Linear is nn.modules.linear.Linear": nn.Linear is nn.modules.linear.Linear,
            "nn.Conv2d is nn.modules.conv.Conv2d": nn.Conv2d is nn.modules.conv.Conv2d,
            "nn.Sequential is nn.modules.container.Sequential": nn.Sequential
            is nn.modules.container.Sequential,
            "nn.Module is nn.modules.module.Module": nn.Module is nn.modules.module.Module,
            "nn.Parameter is nn.parameter.Parameter": nn.Parameter is nn.parameter.Parameter,
        }
    return pairs | {
        "nn.Linear.__module__": nn.Linear.__module__,
        "repr(type(nn.Linear(1, 1)))": repr(type(nn.Linear(1, 1))),
        "public classes in torch.nn that are Module subclasses": sum(
            isinstance(obj, type) and issubclass(obj, nn.Module) for obj in vars(nn).values()
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(aliases())
