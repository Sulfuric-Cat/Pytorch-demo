"""Tensor hooks

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def tensor_hooks(scale: float = 10.0) -> dict[str, Any]:
    """Observe and rewrite gradients on their way back with tensor hooks.

    `register_hook` fires when the gradient with respect to that tensor has been
    computed and may return a replacement. On a leaf it runs before the
    gradient is added to `.grad`; `register_post_accumulate_grad_hook` runs
    after, which is the right place to read or post-process `.grad` itself.
    """
    log: list[str] = []
    w = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    h = w * 2
    loss = h.sum()

    def scale_grad(grad: torch.Tensor) -> torch.Tensor:
        log.append(f"hook on h: got {grad.tolist()}, returns it times {scale}")
        # Returning a tensor replaces the gradient for everything upstream.
        return grad * scale

    handles = [
        h.register_hook(scale_grad),
        w.register_hook(lambda grad: log.append(f"hook on w: got {grad.tolist()}")),
        w.register_post_accumulate_grad_hook(
            lambda leaf: log.append(f"post-accumulate hook on w: w.grad is {leaf.grad.tolist()}")
        ),
    ]
    loss.backward()
    first = w.grad.clone()
    # Hooks stay until removed. Forgetting this is how gradient-logging code
    # ends up running twice after a notebook cell is executed again.
    for handle in handles:
        handle.remove()
    w.grad = None
    (w * 2).sum().backward()
    return {
        "order of calls": log,
        "w.grad with the hook": first,
        "w.grad on a fresh graph, hooks removed": w.grad,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(tensor_hooks())
