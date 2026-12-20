"""norm_first: post-LN and pre-LN through a deep stack

From torch-tour core/23, Attention and transformers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t23_attention.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """Run tiny training steps on one intra-op thread, then restore the setting.

    Splitting matrices of a few hundred elements over a thread pool costs more
    than it saves, and on a busy machine the pool can make each step much slower.
    """
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(saved)


def norm_first_depth(depth: int = 12, d_model: int = 32, seed: int = 0) -> dict[str, Any]:
    """Residual-stream size and gradient norms per layer, at initialization.

    Post-LN (`norm_first=False`, the original transformer and the PyTorch
    default) normalizes after each residual add, so every layer's output has
    unit spread. Pre-LN (`norm_first=True`) normalizes only the branch input,
    so the residual stream keeps growing with depth and needs the final
    LayerNorm that `TransformerEncoder(norm=...)` provides.
    """
    curves: dict[str, dict[str, list[float]]] = {
        "std of the residual stream": {},
        "grad norm of each layer's linear1": {},
    }
    # Many tiny ops: one thread avoids thread-pool overhead on a busy machine.
    with single_thread():
        for norm_first in (False, True):
            torch.manual_seed(seed)
            layer = nn.TransformerEncoderLayer(
                d_model, 4, 2 * d_model, dropout=0.0, batch_first=True, norm_first=norm_first
            )
            final = nn.LayerNorm(d_model) if norm_first else None
            with warnings.catch_warnings():
                # Pre-LN stacks warn that they cannot use nested tensors; irrelevant here.
                warnings.simplefilter("ignore", UserWarning)
                stack = nn.TransformerEncoder(layer, depth, norm=final, enable_nested_tensor=False)
            x = torch.randn(8, 10, d_model, generator=torch.Generator().manual_seed(seed))
            spreads, h = [], x
            with torch.no_grad():
                for block in stack.layers:
                    h = block(h)
                    spreads.append(float(h.std()))
            # A random projection of the output as the loss: gradients of a fixed,
            # data-independent objective, so only the architecture differs.
            direction = torch.randn(8, 10, d_model, generator=torch.Generator().manual_seed(1))
            (stack(x) * direction).sum().backward()
            name = "pre-LN (norm_first=True)" if norm_first else "post-LN (norm_first=False)"
            curves["std of the residual stream"][name] = spreads
            curves["grad norm of each layer's linear1"][name] = [
                float(block.linear1.weight.grad.norm()) for block in stack.layers
            ]
    return {"curves": curves, "layers": list(range(1, depth + 1))}


if __name__ == "__main__":
    from pprint import pprint

    pprint(norm_first_depth())
