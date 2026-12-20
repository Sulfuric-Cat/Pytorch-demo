"""What torch.compile captures

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch._dynamo
import torch._inductor
from torch._dynamo.backends.common import aot_autograd
from torch._functorch.aot_autograd import make_boxed_func


def _target(target: Any) -> str:
    """A short readable name for an fx node target."""
    if isinstance(target, str):
        return target
    text = str(target)
    if text.startswith("<"):  # builtins print as "<built-in function add>"
        return getattr(target, "__name__", text)
    return text


def _rows(gm: torch.fx.GraphModule) -> list[dict[str, Any]]:
    """An fx graph as plain rows: one dict per node."""
    return [
        {
            "name": node.name,
            "op": node.op,
            "target": _target(node.target),
            "inputs": [arg.name for arg in node.all_input_nodes],
        }
        for node in gm.graph.nodes
    ]


def _recorder() -> tuple[list[torch.fx.GraphModule], Any]:
    """A backend that keeps every graph it is given and runs it unchanged.

    A backend is any callable `(GraphModule, example_inputs) -> callable`.
    Returning `gm.forward` means "run the captured graph as ordinary Python",
    which is exactly what backend="eager" does, so the number of graphs
    collected is the number of compilations.
    """
    graphs: list[torch.fx.GraphModule] = []

    def backend(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
        graphs.append(gm)
        return gm.forward

    return graphs, backend


def captured_graph(n: int = 4, scale: float = 2.0) -> dict[str, Any]:
    """Record the graph Dynamo traces and the ATen graph AOTAutograd lowers it to.

    Both recorders are custom backends, so no C++ compiler is involved: the
    captured graphs are run as plain Python.
    """

    def f(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        a = torch.sin(x) + y
        return a.relu() * scale

    x, y = torch.linspace(-1, 1, n), torch.ones(n)
    aten_graphs: list[torch.fx.GraphModule] = []

    def aten_recorder(gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]):
        aten_graphs.append(gm)
        # AOTAutograd calls its compiled functions with one list of arguments
        # ("boxed") so it can free inputs early; make_boxed_func adapts gm.forward.
        return make_boxed_func(gm.forward)

    try:
        dynamo_graphs, recorder = _recorder()
        out_recorded = torch.compile(f, backend=recorder)(x, y)
        # aot_autograd() wraps a compiler so that it receives the graph after
        # functionalization and lowering to ATen operators (what inductor sees).
        out_aten = torch.compile(f, backend=aot_autograd(fw_compiler=aten_recorder))(x, y)
        out_eager_backend = torch.compile(f, backend="eager")(x, y)
        out_aot_eager = torch.compile(f, backend="aot_eager")(x, y)
    finally:
        # Compiled code is cached on the function's code object for the whole
        # process. Resetting keeps this demo from affecting the next one.
        torch.compiler.reset()

    expected = f(x, y)
    return {
        "dynamo code": dynamo_graphs[0].code.strip(),
        "dynamo nodes": _rows(dynamo_graphs[0]),
        "aten code": aten_graphs[0].code.strip(),
        "aten nodes": _rows(aten_graphs[0]),
        # The Python closure variable `scale` was burned into the graph as a constant.
        "constant in graph": dynamo_graphs[0].code.count(str(scale)) == 1,
        "outputs equal eager": {
            "recording backend": torch.allclose(out_recorded, expected),
            "aot_autograd recorder": torch.allclose(out_aten, expected),
            'backend="eager"': torch.allclose(out_eager_backend, expected),
            'backend="aot_eager"': torch.allclose(out_aot_eager, expected),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(captured_graph())
