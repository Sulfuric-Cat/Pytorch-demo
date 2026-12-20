"""An ExportedProgram, piece by piece

From torch-tour core/33, torch.export. Runs on its own; needs torch.

Generated from src/torch_tour/core/t33_export.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.export.exported_program import ModuleCallEntry
from torch.export.graph_signature import (
    ExportGraphSignature,
    InputKind,
    InputSpec,
    OutputKind,
    OutputSpec,
)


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


def _rows(ep: torch.export.ExportedProgram) -> list[dict[str, Any]]:
    """The exported graph as plain rows, with the tensor shape each node produces."""
    rows = []
    for node in ep.graph.nodes:
        value = node.meta.get("val")
        shape = "×".join(str(d) for d in value.shape) if isinstance(value, torch.Tensor) else ""
        rows.append(
            {
                "name": node.name,
                "op": node.op,
                "target": _target(node.target),
                "inputs": [arg.name for arg in node.all_input_nodes],
                "shape": shape if isinstance(value, torch.Tensor) else "",
            }
        )
    return rows


def exported_program(batch: int = 2, size: int = 8) -> dict[str, Any]:
    """Export a small conv net and look at everything the result carries."""
    torch.manual_seed(0)
    model = SmallConvNet().eval()
    x = torch.randn(batch, 1, size, size)
    ep = torch.export.export(model, (x,))
    signature: ExportGraphSignature = ep.graph_signature

    def describe(spec: InputSpec | OutputSpec) -> dict[str, str]:
        return {
            "graph name": spec.arg.name,
            "kind": spec.kind.name,
            "refers to": spec.target or "(the caller)",
        }

    # Parameters and buffers are "lifted": they become graph inputs, and the
    # signature records which input is which. The graph itself holds no weights.
    inputs = [describe(spec) for spec in signature.input_specs]
    outputs = [describe(spec) for spec in signature.output_specs]
    kinds = {
        InputKind.PARAMETER: "parameter",
        InputKind.BUFFER: "buffer",
        InputKind.CONSTANT_TENSOR: "constant",
        InputKind.USER_INPUT: "user input",
    }
    calls: list[ModuleCallEntry] = ep.module_call_graph
    return {
        "type": type(ep).__name__,
        "code": ep.graph_module.print_readable(print_output=False),
        "nodes": _rows(ep),
        "node kinds": {
            spec.arg.name: kinds.get(spec.kind, "user input") for spec in signature.input_specs
        },
        "inputs": inputs,
        "outputs": outputs,
        "signature": {
            "user_inputs": signature.user_inputs,
            "user_outputs": signature.user_outputs,
            "parameters": signature.parameters,
            "buffers": signature.buffers,
        },
        "state_dict": {name: tuple(t.shape) for name, t in ep.state_dict.items()},
        "facts": {
            # No dynamic_shapes were given, so every size is a constant and
            # there is nothing to constrain.
            "range_constraints": str(ep.range_constraints),
            # The calling convention: how (args, kwargs) flatten into graph inputs.
            "call_spec.in_spec": str(ep.call_spec.in_spec).replace("\n", ""),
            # The original module hierarchy, kept so unflatten can rebuild it.
            "module_call_graph": [entry.fqn or "(root)" for entry in calls],
            "every output is a USER_OUTPUT": all(
                spec.kind == OutputKind.USER_OUTPUT for spec in signature.output_specs
            ),
            "example_inputs shapes": [tuple(t.shape) for t in ep.example_inputs[0]],
            "dialect": ep.dialect,
            "verifiers": [v.__name__ for v in ep.verifiers],
            "named_parameters": [name for name, _ in ep.named_parameters()],
            "named_buffers": [name for name, _ in ep.named_buffers()],
            "ep.module()(x) equals model(x)": torch.allclose(ep.module()(x), model(x)),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(exported_program())
