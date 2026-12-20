"""Guards: what makes a compiled function recompile

From torch-tour core/32, torch.compile. Runs on its own; needs torch.

Generated from src/torch_tour/core/t32_compile.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch._dynamo
import torch._inductor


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


def recompilation_log(dynamic: str = "None") -> list[dict[str, Any]]:
    """Call one compiled function with changing inputs and count compilations.

    `dynamic` is "None" (specialize first, generalize on the first change),
    "True" (symbolic sizes from the start) or "False" (always specialize).
    """
    graphs, backend = _recorder()
    mode = {"None": None, "True": True, "False": False}[dynamic]

    def f(x: torch.Tensor, c: Any) -> torch.Tensor:
        return x * c + x.shape[0]

    compiled = torch.compile(f, backend=backend, dynamic=mode)
    f32, f64 = torch.float32, torch.float64
    calls = [
        ("first call: float32, size 3, c=2", torch.ones(3, dtype=f32), 2),
        ("same again", torch.ones(3, dtype=f32), 2),
        ("size 4", torch.ones(4, dtype=f32), 2),
        ("size 5", torch.ones(5, dtype=f32), 2),
        ("dtype float64", torch.ones(5, dtype=f64), 2),
        ("Python int c=3", torch.ones(5, dtype=f64), 3),
        ("Python int c=4", torch.ones(5, dtype=f64), 4),
        ("c as a tensor(5)", torch.ones(5, dtype=f64), torch.tensor(5)),
        ("c as a tensor(6)", torch.ones(5, dtype=f64), torch.tensor(6)),
    ]
    rows = []
    try:
        for label, x, c in calls:
            before = len(graphs)
            out = compiled(x, c)
            rows.append(
                {
                    "call": label,
                    "compiled now": len(graphs) > before,
                    "compilations so far": len(graphs),
                    # A symbolic input shows up as an extra SymInt placeholder.
                    "symbolic inputs of newest graph": sum(
                        "Sym" in str(node.type)
                        for node in graphs[-1].graph.nodes
                        if node.op == "placeholder"
                    ),
                    "result correct": torch.equal(out, f(x, c)),
                }
            )
    finally:
        torch.compiler.reset()
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(recompilation_log())
