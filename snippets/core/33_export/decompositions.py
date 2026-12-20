"""Decompositions: from Training IR to core ATen

From torch-tour core/33, torch.export. Runs on its own; needs torch.

Generated from src/torch_tour/core/t33_export.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import torch
from torch import nn
from torch.export import CustomDecompTable


class SmallConvNet(nn.Module):
    """Convolution, batch norm, pooling and a linear head: parameters and buffers."""

    def __init__(self, channels: int = 4, classes: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, channels, 3, padding=1)
        self.bn = nn.BatchNorm2d(channels)
        self.head = nn.Linear(channels, classes)
        self.register_buffer("scale", torch.tensor(2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.bn(self.conv(x)))
        return self.head(h.mean((2, 3))) * self.scale


def _target(target: Any) -> str:
    text = str(target)
    return getattr(target, "__name__", text) if text.startswith("<") else text


def _op_counts(ep: torch.export.ExportedProgram) -> dict[str, int]:
    counts = Counter(_target(node.target) for node in ep.graph.nodes if node.op == "call_function")
    return dict(counts.most_common())


def decompositions(train_mode: bool = True) -> dict[str, Any]:
    """Count operators before and after run_decompositions with three tables."""
    torch.manual_seed(0)
    model = SmallConvNet().train(train_mode)
    x = torch.randn(2, 1, 8, 8)
    training_ir = torch.export.export(model, (x,))
    # An empty table: only functionalize (remove in-place updates), decompose nothing.
    inference_ir = training_ir.run_decompositions({})
    # No table: the default one, which lowers everything to the core ATen set.
    core = training_ir.run_decompositions()

    # A custom table starts from the default and is edited like a dict. Removing
    # an entry keeps that operator whole, which a backend with a fast native
    # linear layer would want.
    table = torch.export.default_decompositions()
    table.pop(torch.ops.aten.linear.default)
    keep_linear = training_ir.run_decompositions(table)

    stages = {
        "Training IR (export)": training_ir,
        "Inference IR ({})": inference_ir,
        "core ATen (default)": core,
        "custom: keep linear": keep_linear,
    }
    expected = model(x) if not train_mode else None
    return {
        "operator counts": {name: _op_counts(ep) for name, ep in stages.items()},
        "default table is a CustomDecompTable": isinstance(table, CustomDecompTable),
        "default table size": len(torch.export.default_decompositions()),
        "dialect": {name: ep.dialect for name, ep in stages.items()},
        # In training mode batch norm updates its running statistics. Training IR
        # shows that as an in-place op; after functionalization the new values
        # are extra graph outputs, recorded in the signature.
        "in-place operators": {
            name: [op for op in _op_counts(ep) if "." in op and op.split(".")[1].endswith("_")]
            for name, ep in stages.items()
        },
        "buffers_to_mutate": {
            name: sorted(ep.graph_signature.buffers_to_mutate.values())
            for name, ep in stages.items()
        },
        "outputs equal (eval mode only)": {
            name: torch.allclose(ep.module()(x), expected, atol=1e-6) for name, ep in stages.items()
        }
        if expected is not None
        else "skipped: train-mode batch norm changes its buffers on every call",
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(decompositions())
