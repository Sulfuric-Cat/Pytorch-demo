"""backward and grad: the two ways into the engine

From torch-tour core/14, Autograd mechanics and the graph. Runs on its own; needs torch.

Generated from src/torch_tour/core/t14_autograd.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def backward_and_grad(a: float = 2.0, b: float = 3.0) -> dict[str, Any]:
    """Differentiate f(x, y) = x²·y + y with every reverse-mode entry point.

    `backward` writes into the `.grad` of leaves (what an optimizer reads);
    `grad` returns the gradients and leaves `.grad` alone (what you want inside
    a larger computation).
    """
    x = torch.tensor(a, requires_grad=True)
    y = torch.tensor(b, requires_grad=True)

    def f() -> torch.Tensor:
        # Rebuilt for every call: one backward pass frees the graph it walked.
        return x**2 * y + y

    f().backward()
    out: dict[str, Any] = {
        "analytic df/dx = 2xy": 2 * a * b,
        "analytic df/dy = x² + 1": a * a + 1,
        "f().backward():  x.grad, y.grad": (x.grad.item(), y.grad.item()),
    }

    # `inputs=` limits which leaves get a gradient. Without clearing first, the
    # new value would be added to the old one (see the accumulation demo).
    x.grad = y.grad = None
    torch.autograd.backward(f(), inputs=[x])
    out["autograd.backward(f(), inputs=[x]):  x.grad, y.grad"] = (x.grad.item(), y.grad)

    x.grad = None
    gx, gy = torch.autograd.grad(f(), [x, y])
    out["autograd.grad(f(), [x, y])"] = (gx.item(), gy.item())
    out["... and .grad afterwards"] = (x.grad, y.grad)

    # Several roots at once: the gradients are summed, each root weighted by its
    # entry in grad_tensors. Here: 1·d(xy) + 10·d(x+y).
    torch.autograd.backward([x * y, x + y], grad_tensors=[torch.tensor(1.0), torch.tensor(10.0)])
    out["backward([x*y, x+y], grad_tensors=[1, 10]):  x.grad, y.grad"] = (
        x.grad.item(),
        y.grad.item(),
    )
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(backward_and_grad())
