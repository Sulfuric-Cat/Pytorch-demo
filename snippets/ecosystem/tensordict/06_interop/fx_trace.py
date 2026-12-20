"""Prototype: symbolic_trace into an FX graph

From torch-tour tensordict/06, Functional calls, vmap, compile and sharing between processes. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t06_interop.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import tensordict.nn as tdn
import tensordict.prototype as td_proto
import torch
from torch import nn


def fx_trace() -> dict[str, Any]:
    """symbolic_trace turns a TensorDictSequential into one torch.fx graph (prototype).

    The graph reads the in_keys, runs every module's ops in one flat
    program, and writes the out_keys: a form that FX passes can rewrite.
    Modules that wrap lambdas cannot be traced.
    """
    torch.manual_seed(0)
    seq = tdn.TensorDictSequential(
        tdn.TensorDictModule(nn.Linear(3, 4), in_keys=["x"], out_keys=["hidden"]),
        tdn.TensorDictModule(nn.ReLU(), in_keys=["hidden"], out_keys=["y"]),
    )
    # torch.fx traces each wrapped nn.Module symbolically; the key lookups
    # become getitem nodes on the input tensordict.
    graph_module = td_proto.symbolic_trace(seq)
    td = tensordict.TensorDict(x=torch.ones(2, 3), batch_size=[2])
    traced = graph_module(td.clone())
    out = {
        "type": type(graph_module).__name__,
        "is a TDGraphModule": isinstance(graph_module, td_proto.fx.TDGraphModule),
        "graph": str(graph_module.graph).strip(),
        "same result as the sequence": bool(torch.equal(traced["y"], seq(td.clone())["y"])),
    }
    try:
        td_proto.symbolic_trace(
            tdn.TensorDictModule(lambda x: x + 1, in_keys=["x"], out_keys=["y"])
        )
    except RuntimeError as err:
        out["tracing a lambda module"] = f"RuntimeError: {str(err).splitlines()[0][:120]}"
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(fx_trace())
