"""Learning rate, momentum and betas

From torch-tour core/26, Optimizers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t26_optimizers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn

Surface = Callable[[torch.Tensor], torch.Tensor]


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


def surface_grid(name: str, condition: float = 20.0, resolution: int = 80) -> dict[str, Any]:
    """The surface sampled on a grid, in the layout matplotlib's contour expects."""
    spec = loss_surface(name, condition)
    xs = torch.linspace(*spec["x"], resolution)
    ys = torch.linspace(*spec["y"], resolution)
    # indexing="xy" gives z[row = y, column = x], which is what contour wants.
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    z = spec["f"](torch.stack([gx, gy], dim=-1))
    return {"x": xs, "y": ys, "z": z, "log": spec["log"]}


def _descend(
    f: Surface,
    start: tuple[float, float],
    make: Callable[[list[nn.Parameter]], torch.optim.Optimizer],
    steps: int,
    sparse: bool = False,
) -> dict[str, Any]:
    """Run one optimizer from `start` and record every point it visits."""
    # Shape (1, 2) instead of (2,): Muon only accepts 2-D parameters, and using
    # one shape for all algorithms keeps the race fair and the code uniform.
    p = nn.Parameter(torch.tensor([list(start)]))
    optimizer = make([p])
    evaluations = 0

    def closure() -> torch.Tensor:
        nonlocal evaluations
        evaluations += 1
        optimizer.zero_grad()
        loss = f(p).sum()
        loss.backward()
        if sparse:
            # SparseAdam refuses dense gradients. A sparse tensor that lists
            # every entry lets it join the race, and it then follows Adam's path.
            p.grad = p.grad.to_sparse()
        return loss

    path = [p.detach().clone()[0]]
    diverged_at = None
    for step in range(1, steps + 1):
        # Passing the closure works for every algorithm; only LBFGS requires it.
        optimizer.step(closure)
        point = p.detach().clone()[0]
        if not bool(torch.isfinite(point).all()) or float(point.abs().max()) > 1e3:
            # Too large a learning rate: stop instead of plotting infinities.
            diverged_at = step
            break
        path.append(point)
    points = torch.stack(path)
    return {
        "path": points,
        "loss": f(points).tolist(),
        "function evaluations": evaluations,
        "diverged at step": diverged_at,
    }


def knobs(
    surface: str = "bowl",
    condition: float = 20.0,
    lr: float = 0.05,
    momentum: float = 0.9,
    nesterov: bool = False,
    adam_lr: float = 0.2,
    beta1: float = 0.9,
    beta2: float = 0.999,
    steps: int = 60,
) -> dict[str, Any]:
    """What the main hyperparameters of SGD and Adam do to the path.

    On the bowl, plain SGD is stable only while lr * curvature < 2 in the
    steepest direction, that is lr < 2 / condition. Momentum averages the
    zig-zag away and keeps moving along the flat direction.
    """
    spec = loss_surface(surface, condition)
    makers = {
        "SGD": lambda params: torch.optim.SGD(params, lr=lr),
        f"SGD, momentum={momentum:g}": lambda params: torch.optim.SGD(
            # Nesterov evaluates the gradient "one momentum step ahead", which
            # damps the oscillation that heavy-ball momentum adds.
            params,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov and momentum > 0,
        ),
        f"Adam, betas=({beta1:g}, {beta2:g})": lambda params: torch.optim.Adam(
            # beta1 is the momentum of the gradient average, beta2 the memory
            # of the squared-gradient average that sets the per-coordinate scale.
            params,
            lr=adam_lr,
            betas=(beta1, beta2),
        ),
    }
    runs = {name: _descend(spec["f"], spec["start"], make, steps) for name, make in makers.items()}
    return {
        "surface": surface,
        "grid": surface_grid(surface, condition),
        "runs": runs,
        "SGD stability limit on the bowl (2 / condition)": 2.0 / condition,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(knobs())
