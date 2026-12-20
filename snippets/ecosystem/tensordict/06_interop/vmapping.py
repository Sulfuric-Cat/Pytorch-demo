"""Stacked weights and torch.vmap

From torch-tour tensordict/06, Functional calls, vmap, compile and sharing between processes. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t06_interop.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from typing import Any

import tensordict
import tensordict.nn as tdn
import torch
from torch import nn


def _mlp(hidden: int = 8) -> nn.Module:
    return nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, 1))


def vmapping(models: int = 8, batch: int = 32, seed: int = 0) -> dict[str, Any]:
    """Run many models of one architecture as one batched call.

    from_modules stacks their weights along a new batch dimension; torch.vmap
    maps a function that loads one weight set with to_module over it.
    functional_vmap does the same in one call. vmap also maps over the batch
    dimension of a TensorDict input.
    """
    torch.manual_seed(seed)
    nets = [_mlp() for _ in range(models)]
    template = _mlp()
    stacked = tensordict.from_modules(*nets)
    x = torch.randn(batch, 2)

    def run(p: Any, inputs: torch.Tensor) -> torch.Tensor:
        with p.to_module(template):
            return template(inputs)

    batched = torch.vmap(run, (0, None))
    with torch.no_grad():
        # The first vmap call pays a one-off setup cost; time the second.
        mapped = batched(stacked, x)
        start = time.perf_counter()
        looped = torch.stack([n(x) for n in nets])
        loop_ms = (time.perf_counter() - start) * 1e3
        start = time.perf_counter()
        mapped = batched(stacked, x)
        vmap_ms = (time.perf_counter() - start) * 1e3
    with torch.no_grad():
        fv = tdn.functional_vmap(template, params=stacked, args=(x,))
    # vmap over a TensorDict maps over its first batch dimension.
    rows = tensordict.TensorDict(a=torch.ones(3, 4), b=torch.arange(3.0), batch_size=[3])
    per_row = torch.vmap(lambda td: td["a"].sum() * td["b"])(rows)
    return {
        "stacked weights": repr(stacked),
        "vmap output shape": list(mapped.shape),
        "vmap equals a Python loop": bool(torch.allclose(mapped, looped, atol=1e-6)),
        "functional_vmap equals vmap": bool(torch.allclose(fv, mapped)),
        # vmap with to_module has a fixed cost per call (tens of ms on a CPU
        # here), so a loop over a few tiny models is faster. vmap pays off when
        # the work per model grows, and on an accelerator, where one batched
        # kernel replaces one launch per model.
        "milliseconds (loop, vmap)": (round(loop_ms, 3), round(vmap_ms, 3)),
        "vmap over a TensorDict's rows": per_row.tolist(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(vmapping())
