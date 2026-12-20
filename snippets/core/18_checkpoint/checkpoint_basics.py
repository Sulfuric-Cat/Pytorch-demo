"""checkpoint: recompute instead of remember

From torch-tour core/18, Gradient checkpointing. Runs on its own; needs torch.

Generated from src/torch_tour/core/t18_checkpoint.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def checkpoint_basics() -> dict[str, Any]:
    """One block of a network, with and without `checkpoint`.

    The checkpointed call keeps only the block's inputs. When backward reaches
    the block it runs the function a second time to get the activations back,
    uses them and drops them. The gradients are the same.
    """
    torch.manual_seed(0)
    block = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 8), nn.Tanh())
    x = torch.randn(4, 8)
    runs = {"count": 0}

    def run_block(inp: torch.Tensor) -> torch.Tensor:
        runs["count"] += 1
        return block(inp)

    run_block(x).sum().backward()
    plain = [p.grad.clone() for p in block.parameters()]
    block.zero_grad()

    runs["count"] = 0
    # use_reentrant=False is the implementation the docs recommend; it has to
    # be passed explicitly (see below for what happens otherwise).
    out = checkpoint(run_block, x, use_reentrant=False)
    after_forward = runs["count"]
    out.sum().backward()
    after_backward = runs["count"]
    checkpointed = [p.grad.clone() for p in block.parameters()]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        legacy = checkpoint(run_block, x)
    omitted = str(caught[0].message) if caught else "no warning"

    # Called without a function, checkpoint returns a decorator.
    @checkpoint(use_reentrant=False)
    def decorated(inp: torch.Tensor) -> torch.Tensor:
        return block(inp)

    return {
        "function executions after forward": after_forward,
        "function executions after backward": after_backward,
        "gradients identical to the plain run": all(
            torch.equal(a, b) for a, b in zip(plain, checkpointed, strict=True)
        ),
        "warning when use_reentrant is omitted": omitted,
        # Omitted means the old reentrant variant: the forward ran under
        # no_grad, and with an input that does not require grad the output has
        # no graph at all (see the pitfalls demo).
        "output.requires_grad when it is omitted": legacy.requires_grad,
        "output.requires_grad with use_reentrant=False": out.requires_grad,
        "decorator form gives the same output": bool(torch.equal(decorated(x), out)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(checkpoint_basics())
