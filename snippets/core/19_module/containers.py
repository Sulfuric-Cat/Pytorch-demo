"""Containers: Sequential, ModuleList, ModuleDict, ParameterList, ParameterDict

From torch-tour core/19, Module anatomy, containers and hooks. Runs on its own; needs torch.

Generated from src/torch_tour/core/t19_module.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch
from torch import nn


def containers(layers: int = 3) -> list[dict[str, Any]]:
    """Why layers must live in a container and not in a Python list or dict.

    A plain list hides its layers from the parent module: they are not trained,
    not saved and not moved to the GPU, and nothing warns about it.
    """

    class Holder(nn.Module):
        def __init__(self, held: Any) -> None:
            super().__init__()
            self.held = held

    def row(label: str, held: Any, note: str) -> dict[str, Any]:
        holder = Holder(held)
        return {
            "stored as": label,
            "len": len(held),
            "parameters the parent sees": sum(p.numel() for p in holder.parameters()),
            "state_dict keys": len(holder.state_dict()),
            "note": note,
        }

    make = lambda: [nn.Linear(2, 2) for _ in range(layers)]  # noqa: E731
    seq = nn.Sequential(*make())
    # Sequential is the only container with a forward(): it chains its children.
    # It also supports list-style editing and slicing (a slice is a new Sequential).
    seq.append(nn.ReLU())
    seq.insert(1, nn.Tanh())
    seq.extend([nn.Linear(2, 2)])
    named = nn.Sequential(OrderedDict(first=nn.Linear(2, 2), act=nn.ReLU()))

    mlist = nn.ModuleList(make())
    mlist.append(nn.Linear(2, 2))
    mdict = nn.ModuleDict({"encoder": nn.Linear(2, 2), "decoder": nn.Linear(2, 2)})
    mdict.update({"extra": nn.Linear(2, 2)})
    plist = nn.ParameterList([nn.Parameter(torch.zeros(2)) for _ in range(layers)])
    # Plain tensors put into a ParameterDict or ParameterList become Parameters.
    pdict = nn.ParameterDict({"scale": torch.ones(3), "shift": nn.Parameter(torch.zeros(3))})

    return [
        row("python list", make(), "invisible to the parent: nothing is registered"),
        row("nn.ModuleList", mlist, "a list that registers; you write the loop in forward()"),
        row("nn.ModuleDict", mdict, f"keys {list(mdict.keys())}; choose a branch by name"),
        row(
            "nn.Sequential",
            seq,
            f"callable: output shape {tuple(seq(torch.zeros(5, 2)).shape)}; "
            f"seq[:2] is a {type(seq[:2]).__name__}",
        ),
        row(
            "nn.Sequential(OrderedDict)",
            named,
            f"children named {[n for n, _ in named.named_children()]}",
        ),
        row("nn.ParameterList", plist, "a list of parameters, e.g. one scale per layer"),
        row(
            "nn.ParameterDict",
            pdict,
            f"plain tensor became {type(pdict['scale']).__name__}",
        ),
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(containers())
