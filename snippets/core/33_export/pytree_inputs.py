"""Dataclasses and nested containers as inputs

From torch-tour core/33, torch.export. Runs on its own; needs torch.

Generated from src/torch_tour/core/t33_export.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.utils._pytree as pytree
from torch import nn


# Dataclasses used as inputs or outputs must be importable module-level classes:
# export stores their qualified name in the program's calling convention.
@dataclass
class Batch:
    image: torch.Tensor
    mask: torch.Tensor


@dataclass
class Stats:
    total: torch.Tensor
    count: torch.Tensor


def pytree_inputs() -> dict[str, Any]:
    """Export a module whose inputs and outputs are dataclasses, dicts and lists."""

    class Masked(nn.Module):
        def forward(self, batch: Batch, extra: dict[str, list[torch.Tensor]]) -> Stats:
            total = (batch.image * batch.mask).sum(1) + extra["bias"][0]
            return Stats(total=total, count=batch.mask.sum(1))

    # Dicts, lists and tuples are understood out of the box; a dataclass must be
    # registered so export knows how to flatten it into tensors and back.
    for cls in (Batch, Stats):
        # The registry is process-wide and warns when a class is registered a
        # second time, which happens whenever this demo is run again.
        if cls not in pytree.SUPPORTED_NODES:
            torch.export.register_dataclass(cls, serialized_type_name=f"torch_tour.{cls.__name__}")

    @dataclass
    class Unregistered:
        image: torch.Tensor

    class Plain(nn.Module):
        def forward(self, item: Unregistered) -> torch.Tensor:
            return item.image * 2

    try:
        torch.export.export(Plain(), (Unregistered(torch.ones(2)),))
        unregistered = "exported"
    except Exception as err:
        # Keep the advice, drop the long class path in front of it.
        advice = ". ".join(str(err).split(". ")[1:3])
        unregistered = f"ValueError: Unsupported input type ... {advice}."

    batch = Batch(image=torch.arange(10.0).reshape(2, 5), mask=torch.ones(2, 5))
    extra = {"bias": [torch.tensor(1.0)]}
    ep = torch.export.export(Masked(), (batch, extra))
    out = ep.module()(batch, extra)
    return {
        "unregistered dataclass": unregistered,
        # Every leaf tensor became one flat graph input, named after its path.
        "flat graph inputs": ep.graph_signature.user_inputs,
        "flat graph outputs": ep.graph_signature.user_outputs,
        "type of the result": type(out).__name__,
        "total": out.total.tolist(),
        "count": out.count.tolist(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(pytree_inputs())
