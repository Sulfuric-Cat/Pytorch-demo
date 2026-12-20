"""Closures and LBFGS

From torch-tour core/26, Optimizers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t26_optimizers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def loss_surface(name: str, condition: float = 20.0) -> dict[str, Any]:
    """A 2-D test function: its formula, a start point, plot limits and its minima.

    The last dimension of the argument holds (x, y), so the same function
    evaluates one point for the optimizer and a whole grid for the contour plot.
    """
    if name == "bowl":
        # `condition` is the ratio of the two curvatures. A large ratio is what
        # makes plain gradient descent zig-zag: the lr that is safe for the steep
        # y direction is far too small for the flat x direction.
        def bowl(p: torch.Tensor) -> torch.Tensor:
            return 0.5 * (p[..., 0] ** 2 + condition * p[..., 1] ** 2)

        return {"f": bowl, "start": (-4.0, 1.5), "x": (-5.0, 5.0), "y": (-3.0, 3.0), "log": False}
    if name == "rosenbrock":
        # A curved, nearly flat valley: finding the valley is easy, following it
        # to the minimum at (1, 1) is slow for every first-order method.
        def rosenbrock(p: torch.Tensor) -> torch.Tensor:
            return (1 - p[..., 0]) ** 2 + 100 * (p[..., 1] - p[..., 0] ** 2) ** 2

        return {
            "f": rosenbrock,
            "start": (-1.2, 1.0),
            "x": (-2.0, 2.0),
            "y": (-1.0, 3.0),
            "log": True,
        }
    if name == "saddle":
        # Curves up along x and down along y at the origin, with two minima at
        # y = +1 and y = -1. The start is almost on the ridge, where the gradient
        # along y is tiny: methods that normalise per coordinate leave quickly.
        def saddle(p: torch.Tensor) -> torch.Tensor:
            return 0.5 * p[..., 0] ** 2 - 0.5 * p[..., 1] ** 2 + 0.25 * p[..., 1] ** 4

        return {
            "f": saddle,
            "start": (-2.5, 0.01),
            "x": (-3.0, 3.0),
            "y": (-2.0, 2.0),
            "log": False,
        }
    raise ValueError(f"unknown surface {name!r}; choose bowl, rosenbrock or saddle")


def closure_lbfgs(outer_steps: int = 8, max_iter: int = 10) -> dict[str, Any]:
    """Why some optimizers need a closure, shown with LBFGS on the Rosenbrock function.

    LBFGS builds a model of the curvature from recent gradients and searches
    along a line, so one `step` has to evaluate the loss several times. It
    cannot do that with a number you computed beforehand: it needs a function
    it can call again.
    """
    spec = loss_surface("rosenbrock")
    p = nn.Parameter(torch.tensor([list(spec["start"])]))
    optimizer = torch.optim.LBFGS(
        [p], lr=1.0, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe"
    )
    calls = 0

    def closure() -> torch.Tensor:
        nonlocal calls
        calls += 1
        # The closure must do the whole forward-backward itself: clear the old
        # gradients, compute the loss, backpropagate, and return the loss.
        optimizer.zero_grad()
        loss = spec["f"](p).sum()
        loss.backward()
        return loss

    rows = []
    for step in range(1, outer_steps + 1):
        optimizer.step(closure)
        rows.append(
            {
                "step() call": step,
                "closure calls so far": calls,
                "loss": float(spec["f"](p.detach()).sum()),
            }
        )

    # The same budget of gradient evaluations given to Adam.
    q = nn.Parameter(torch.tensor([list(spec["start"])]))
    adam = torch.optim.Adam([q], lr=0.05)
    for _ in range(calls):
        adam.zero_grad()
        spec["f"](q).sum().backward()
        adam.step()

    try:
        torch.optim.LBFGS([{"params": [p]}, {"params": [q]}])
        groups = "accepted"
    except ValueError as err:
        groups = str(err)
    return {
        "LBFGS": rows,
        "LBFGS point": p.detach()[0],
        "Adam loss after the same number of gradient evaluations": float(spec["f"](q.detach())),
        # A full-batch method with one global curvature model: no parameter groups.
        "LBFGS with two parameter groups": groups,
        "state kept by LBFGS": sorted(optimizer.state_dict()["state"][0]),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(closure_lbfgs())
