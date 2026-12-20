"""make_fx: tracing at the ATen level

From torch-tour core/35, torch.fx. Runs on its own; needs torch.

Generated from src/torch_tour/core/t35_fx.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.fx as fx
from torch._decomp import get_decompositions
from torch.fx.experimental.proxy_tensor import make_fx


def _target(target: Any) -> str:
    """A short readable name for a node target."""
    if isinstance(target, str):
        return target
    text = str(target)
    if text.startswith("<"):  # builtins print as "<built-in function add>"
        return getattr(target, "__name__", text)
    return text


def _calls(graph: fx.Graph) -> list[str]:
    return [_target(node.target) for node in graph.nodes if node.op.startswith("call")]


def aten_tracing(decompose: bool = True, mode: str = "real") -> dict[str, Any]:
    """torch.fx.experimental.proxy_tensor.make_fx records what the dispatcher executes.

    Experimental. Unlike symbolic_trace it runs the function on real (or fake)
    tensors, so it sees ATen operators and knows every shape. `mode` is "real",
    "fake" (no data, shapes only) or "symbolic" (sizes become symbols).
    """

    def f(x):
        return torch.nn.functional.silu(x) @ x.T

    x = torch.randn(3, 4)
    # A decomposition table maps an operator to a function built from simpler ones.
    table = get_decompositions([torch.ops.aten.silu]) if decompose else None
    gm = make_fx(f, decomposition_table=table, tracing_mode=mode)(x)
    torch_level = fx.symbolic_trace(f)
    placeholder = next(n for n in gm.graph.nodes if n.op == "placeholder")

    def branch(t: torch.Tensor) -> torch.Tensor:
        return t * 2 if t.sum() > 0 else t

    try:
        make_fx(branch)(torch.ones(2))
        data_branch = "traced"
    except RuntimeError as err:
        data_branch = f"RuntimeError: {str(err)[:140]}"
    return {
        "symbolic_trace sees": _calls(torch_level.graph),
        "make_fx sees": _calls(gm.graph),
        "make_fx code": gm.code.strip(),
        # node.meta["val"] holds a FakeTensor (shape, dtype, device, no data);
        # in symbolic mode its sizes are symbols.
        "node.meta['val'] of the input": str(placeholder.meta["val"]),
        "result equals eager": torch.allclose(gm(x), f(x), atol=1e-6),
        "branch on tensor values": data_branch,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(aten_tracing())
