"""All fifteen algorithms on one loss surface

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


def race_table() -> dict[str, tuple[type[torch.optim.Optimizer], dict[str, Any], bool]]:
    """Every algorithm with a learning rate that works on the bowl.

    The third entry marks algorithms whose step is proportional to the raw
    gradient (at least at the start). They need a much smaller lr on Rosenbrock,
    whose gradients are hundreds of times larger than the bowl's.
    """
    o = torch.optim
    return {
        "SGD": (o.SGD, {"lr": 0.02}, True),
        "SGD + momentum": (o.SGD, {"lr": 0.02, "momentum": 0.9}, True),
        "ASGD": (o.ASGD, {"lr": 0.02}, True),
        "Adagrad": (o.Adagrad, {"lr": 0.5}, False),
        "Adadelta": (o.Adadelta, {"lr": 5.0}, False),
        "RMSprop": (o.RMSprop, {"lr": 0.05}, False),
        "Rprop": (o.Rprop, {"lr": 0.05}, False),
        "Adam": (o.Adam, {"lr": 0.2}, False),
        "AdamW": (o.AdamW, {"lr": 0.2}, False),
        "Adamax": (o.Adamax, {"lr": 0.2}, False),
        "NAdam": (o.NAdam, {"lr": 0.2}, False),
        # RAdam runs as un-normalised momentum SGD for its first five steps, so
        # it needs an SGD-sized lr; afterwards it ramps its adaptive step up
        # slowly (a built-in warmup), which makes it look slow in a short race.
        "RAdam": (o.RAdam, {"lr": 0.05}, True),
        "Adafactor": (o.Adafactor, {"lr": 0.1}, False),
        # Muon's default weight_decay is 0.1; switched off so the path shows the
        # update rule alone.
        "Muon": (o.Muon, {"lr": 0.15, "weight_decay": 0.0}, False),
        "SparseAdam": (o.SparseAdam, {"lr": 0.2}, False),
        # One LBFGS step may evaluate the function several times (line search).
        "LBFGS": (o.LBFGS, {"lr": 1.0, "max_iter": 4, "line_search_fn": "strong_wolfe"}, False),
    }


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


def optimizer_race(
    surface: str = "bowl",
    condition: float = 20.0,
    steps: int = 60,
    lr_scale: float = 1.0,
    algorithms: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Start every torch.optim algorithm at the same point and record its path.

    Each algorithm gets its own learning rate (see `race_table`), because a
    single value cannot suit both SGD and Adam; `lr_scale` multiplies all of
    them. An empty `algorithms` means all sixteen entries (SGD appears twice,
    with and without momentum).
    """
    spec = loss_surface(surface, condition)
    table = race_table()
    results: dict[str, Any] = {}
    for name in algorithms or tuple(table):
        cls, options, gradient_sized = table[name]
        options = dict(options)
        # Rosenbrock's gradients are far larger than the bowl's, so algorithms
        # whose step scales with the gradient would overshoot with the bowl's lr.
        surface_factor = 0.05 if (surface == "rosenbrock" and gradient_sized) else 1.0
        options["lr"] = options["lr"] * lr_scale * surface_factor
        run = _descend(
            spec["f"],
            spec["start"],
            lambda params, cls=cls, options=options: cls(params, **options),
            steps,
            sparse=name == "SparseAdam",
        )
        results[name] = run | {"lr": options["lr"]}
    return {
        "surface": surface,
        "grid": surface_grid(surface, condition),
        "runs": results,
        "table": [
            {
                "algorithm": name,
                "lr": run["lr"],
                "final loss": run["loss"][-1],
                "function evaluations": run["function evaluations"],
                "diverged at step": run["diverged at step"],
            }
            for name, run in results.items()
        ],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(optimizer_race())
