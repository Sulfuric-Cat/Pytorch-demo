"""The weight cache (cache_enabled)

From torch-tour core/30, Automatic mixed precision. Runs on its own; needs torch.

Generated from src/torch_tour/core/t30_amp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def _count_casts(outputs: list[torch.Tensor]) -> int:
    """Distinct dtype conversions recorded in the autograd graph behind `outputs`."""
    found: dict[int, Any] = {}
    stack = [out.grad_fn for out in outputs]
    while stack:
        node = stack.pop()
        if node is None:
            continue
        # A conversion autocast makes of a tensor that requires grad is
        # recorded like any other op, as a ToCopyBackward0 node.
        if type(node).__name__ == "ToCopyBackward0":
            found[id(node)] = node
        stack.extend(parent for parent, _ in node.next_functions)
    return len(found)


def weight_cache(calls: int = 3) -> dict[str, Any]:
    """Count the weight conversions when one layer is called several times in a region.

    Autocast keeps the low-precision copy of each leaf tensor that requires
    grad (the parameters) until the outermost region ends, so a layer applied
    `calls` times converts its weight and bias once. With
    `cache_enabled=False` they are converted on every call. The conversions
    are counted in the autograd graph, where every one of them is a node.
    """
    torch.manual_seed(0)
    layer = nn.Linear(16, 16)
    x = torch.randn(4, 16)
    out: dict[str, Any] = {"calls": calls}
    for cache in (True, False):
        with torch.autocast("cpu", cache_enabled=cache):
            outputs = [layer(x) for _ in range(calls)]
        out[f"weight and bias conversions, cache_enabled={cache}"] = _count_casts(outputs)
    # The input is converted on every call either way; it does not require
    # grad, so those conversions leave no node in the graph.
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(weight_cache())
