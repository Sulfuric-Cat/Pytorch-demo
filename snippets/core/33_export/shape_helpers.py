"""ShapesCollection and AdditionalInputs

From torch-tour core/33, torch.export. Runs on its own; needs torch.

Generated from src/torch_tour/core/t33_export.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from typing import Any

import torch
from torch import nn
from torch.export import Dim


def _quiet() -> contextlib.ExitStack:
    """Silence stdout and stderr: export logs warnings and prints graphs on failure."""
    stack = contextlib.ExitStack()
    sink = io.StringIO()
    stack.enter_context(contextlib.redirect_stdout(sink))
    stack.enter_context(contextlib.redirect_stderr(sink))
    stack.enter_context(warnings.catch_warnings())
    warnings.simplefilter("ignore")
    return stack


def _input_shapes(ep: torch.export.ExportedProgram) -> dict[str, str]:
    """Shapes of the user inputs as export recorded them, symbols included."""
    user = set(ep.graph_signature.user_inputs)
    return {
        node.name: str(tuple(node.meta["val"].shape))
        for node in ep.graph.nodes
        if node.op == "placeholder" and node.name in user
    }


def shape_helpers() -> dict[str, Any]:
    """Two helpers that build the dynamic_shapes specification for you."""

    class Nested(nn.Module):
        def forward(self, inp: dict[str, Any]) -> tuple[torch.Tensor, ...]:
            return inp["x"] * 1, inp["others"][0] * 2, inp["others"][1] * 3

    class Concat(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return torch.cat([x, y], 0).sum(1)

    tx, ty, tz = torch.randn(3, 4, 8), torch.randn(6), torch.randn(6)
    args = ({"x": tx, "others": [ty, tz]},)
    dim = Dim("dim")
    # dynamic_shapes normally mirrors the nesting of the inputs. A
    # ShapesCollection is keyed by the tensors themselves instead.
    collection = torch.export.ShapesCollection()
    collection[tx] = (dim, dim + 1, 8)
    collection[ty] = {0: dim * 2}
    with _quiet():
        nested_spec = collection.dynamic_shapes(Nested(), args)
        ep_nested = torch.export.export(Nested(), args, dynamic_shapes=collection)

    # AdditionalInputs infers dynamism from examples: a dimension that differs
    # between the example calls becomes dynamic, the rest stay static.
    a, b = torch.randn(3, 4), torch.randn(5, 4)
    more = torch.export.AdditionalInputs()
    more.add((a, b))
    more.add((torch.randn(6, 4), torch.randn(2, 4)))
    with _quiet():
        inferred = more.dynamic_shapes(Concat(), (a, b))
        ep_concat = torch.export.export(Concat(), (a, b), dynamic_shapes=more)
        # verify() runs the exported program on every added example.
        more.verify(ep_concat)
    return {
        "ShapesCollection as a nested spec": str(nested_spec),
        "ShapesCollection: input shapes": _input_shapes(ep_nested),
        "AdditionalInputs inferred": str(inferred),
        "AdditionalInputs: input shapes": _input_shapes(ep_concat),
        "AdditionalInputs.verify passed": True,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(shape_helpers())
