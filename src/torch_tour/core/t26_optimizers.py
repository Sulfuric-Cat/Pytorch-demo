"""core/26 · Optimizers.

An optimizer turns gradients into parameter updates, and the fifteen algorithms
in torch.optim differ only in how they scale and remember those gradients.
Seeing them walk over the same loss surface makes the differences concrete, and
knowing the base class (parameter groups, state, hooks) is what lets you save,
resume and customise any of them.

Docs: https://docs.pytorch.org/docs/2.15/optim.html
"""

from __future__ import annotations

import contextlib
import copy
import inspect
from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import nn
from torch.optim import functional as optim_functional
from torch.optim.optimizer import (
    register_optimizer_step_post_hook,
    register_optimizer_step_pre_hook,
)

from torch_tour.env import pick_device
from torch_tour.registry import Api, Topic, demo

_HOOKS = (
    "register_step_pre_hook",
    "register_step_post_hook",
    "register_state_dict_pre_hook",
    "register_state_dict_post_hook",
    "register_load_state_dict_pre_hook",
    "register_load_state_dict_post_hook",
)
_ALGORITHMS = (
    "Adadelta",
    "Adafactor",
    "Adagrad",
    "Adam",
    "AdamW",
    "Adamax",
    "ASGD",
    "LBFGS",
    "Muon",
    "NAdam",
    "RAdam",
    "RMSprop",
    "Rprop",
    "SGD",
    "SparseAdam",
)

TOPIC = Topic(
    id="core/26",
    title="Optimizers",
    summary=(
        "All fifteen torch.optim algorithms racing over 2-D loss surfaces, the Optimizer "
        "base class (parameter groups, state dicts, hooks), implementation flags, weight "
        "decay in Adam versus AdamW, and the functional optimizer API that is new in 2.15."
    ),
    apis=(
        Api("torch.optim.Optimizer"),
        *(Api(f"torch.optim.{name}") for name in _ALGORITHMS),
        Api("torch.optim.Optimizer.step"),
        Api("torch.optim.Optimizer.zero_grad"),
        Api("torch.optim.Optimizer.add_param_group"),
        Api("torch.optim.Optimizer.state_dict"),
        Api("torch.optim.Optimizer.load_state_dict"),
        *(Api(f"torch.optim.Optimizer.{name}") for name in _HOOKS),
        Api("torch.optim.optimizer.register_optimizer_step_pre_hook"),
        Api("torch.optim.optimizer.register_optimizer_step_post_hook"),
        *(
            Api(f"torch.optim.functional.{name}")
            for name in (
                "adadelta",
                "adafactor",
                "adagrad",
                "adam",
                "adamax",
                "adamw",
                "asgd",
                "muon",
                "nadam",
                "radam",
                "rmsprop",
                "rprop",
                "sgd",
                "sparse_adam",
            )
        ),
        Api("torch.optim.swap_in_optimizer_params_and_state"),
        Api("torch.nn.Embedding"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/optim.html#how-to-use-an-optimizer",
        "https://docs.pytorch.org/docs/2.15/optim.html#base-class",
        "https://docs.pytorch.org/docs/2.15/optim.html#algorithms",
        "https://docs.pytorch.org/docs/2.15/optim.html#functional-optimizer-api",
        "https://docs.pytorch.org/docs/2.15/optim.html#optimizer-step-hooks",
        "https://docs.pytorch.org/docs/2.15/optim.html#utilities",
    ),
)

Surface = Callable[[torch.Tensor], torch.Tensor]


@contextlib.contextmanager
def _one_thread() -> Iterator[None]:
    """Run the enclosed tiny-model code on a single thread.

    For tensors this small the arithmetic costs less than handing work to the
    thread pool, and when other processes compete for the cores those hand-offs
    can stall: the same loop was measured at 0.1 s on one thread and over 10 s
    on four on a busy machine. The thread count is process-wide state, so it is
    always put back.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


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


@demo("All fifteen algorithms on one loss surface")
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


@demo("Learning rate, momentum and betas")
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


@demo("Muon and Adafactor: read the constraints first")
def muon_and_adafactor(rows: int = 64, cols: int = 32, ns_steps: int = 5) -> dict[str, Any]:
    """What is special about the two newest algorithms, checked on the installed version.

    Muon orthogonalises the update of a weight matrix, so it accepts 2-D
    parameters only. Adafactor stores one row and one column statistic per
    matrix instead of one number per weight, which is why its state is tiny.
    """
    g = torch.Generator().manual_seed(0)
    out: dict[str, Any] = {}

    # --- Muon: shape constraint ---
    for shape in ((8,), (4, 8), (4, 2, 3, 3)):
        try:
            torch.optim.Muon([nn.Parameter(torch.zeros(shape))])
            out[f"Muon accepts shape {shape}"] = True
        except ValueError as err:
            out[f"Muon accepts shape {shape}"] = f"no: {err}"

    # --- Muon: the update has (nearly) equal singular values ---
    weight = nn.Parameter(torch.randn(4, 6, generator=g))
    before = weight.detach().clone()
    # A gradient whose rows differ in size by a factor of 100.
    gradient = torch.randn(4, 6, generator=g) * torch.tensor([[10.0], [3.0], [1.0], [0.1]])
    # momentum=0 and weight_decay=0 so that the step is the orthogonalised gradient alone.
    muon = torch.optim.Muon(
        [weight], lr=1.0, momentum=0.0, nesterov=False, weight_decay=0.0, ns_steps=ns_steps
    )
    weight.grad = gradient.clone()
    muon.step()
    update = before - weight.detach()
    out["singular values of the gradient"] = torch.linalg.svdvals(gradient)
    # Newton-Schulz with few steps pushes singular values towards 1 without
    # landing exactly on it (the installed code runs it in bfloat16, so do not
    # expect more than two or three digits). The default adjust_lr_fn="original"
    # also multiplies the step by sqrt(max(1, rows / cols)), which is 1 here.
    out["singular values of Muon's update"] = torch.linalg.svdvals(update)

    # --- Muon for matrices, AdamW for everything else (the documented recipe) ---
    model = nn.Sequential(nn.Linear(8, 16), nn.LayerNorm(16), nn.Linear(16, 2))
    matrices = [p for p in model.parameters() if p.ndim == 2]
    others = [p for p in model.parameters() if p.ndim != 2]
    optim_muon = torch.optim.Muon(matrices, lr=0.02, momentum=0.95)
    optim_adamw = torch.optim.AdamW(others, lr=3e-4, weight_decay=0.01)
    x = torch.randn(32, 8, generator=g)
    loss_before = float(model(x).square().mean().detach())
    with _one_thread():
        for _ in range(10):
            optim_muon.zero_grad()
            optim_adamw.zero_grad()
            model(x).square().mean().backward()
            optim_muon.step()
            optim_adamw.step()
    out["two optimizers, one model: parameters handled"] = {
        "Muon": len(matrices),
        "AdamW": len(others),
    }
    loss_after = float(model(x).square().mean().detach())
    out["loss before / after 10 steps"] = (loss_before, loss_after)

    # --- Adafactor: factored second moment ---
    matrix = nn.Parameter(torch.randn(rows, cols, generator=g))
    vector = nn.Parameter(torch.randn(cols, generator=g))
    adafactor = torch.optim.Adafactor([matrix, vector], lr=0.01)
    adam = torch.optim.Adam([matrix, vector], lr=0.01)
    (matrix.square().sum() + vector.square().sum()).backward()
    adafactor.step()
    adam.step()

    def state_shapes(optimizer: torch.optim.Optimizer, p: nn.Parameter) -> dict[str, tuple]:
        return {k: tuple(v.shape) for k, v in optimizer.state[p].items() if torch.is_tensor(v)}

    def state_numbers(optimizer: torch.optim.Optimizer) -> int:
        return sum(
            v.numel() for s in optimizer.state.values() for v in s.values() if torch.is_tensor(v)
        )

    out["Adafactor state for the matrix"] = state_shapes(adafactor, matrix)
    # A 1-D parameter cannot be factored, so it keeps a full `variance`.
    out["Adafactor state for the vector"] = state_shapes(adafactor, vector)
    out["Adam state for the matrix"] = state_shapes(adam, matrix)
    out["numbers stored: Adafactor"] = state_numbers(adafactor)
    out["numbers stored: Adam"] = state_numbers(adam)
    out["parameters"] = matrix.numel() + vector.numel()
    return out


@demo("The Optimizer base class")
def base_class() -> dict[str, Any]:
    """param_groups, add_param_group, state, state_dict / load_state_dict and zero_grad."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    optimizer = torch.optim.SGD(model[0].parameters(), lr=0.1, momentum=0.9)
    out: dict[str, Any] = {"type is an Optimizer": isinstance(optimizer, torch.optim.Optimizer)}

    # A group is a dict: its parameters plus every hyperparameter. Options that
    # a group does not set are filled from `optimizer.defaults`.
    optimizer.add_param_group({"params": model[2].parameters(), "lr": 0.01})
    out["param_groups"] = [
        {k: (len(v) if k == "params" else v) for k, v in group.items() if k in ("params", "lr")}
        for group in optimizer.param_groups
    ]
    out["defaults"] = {k: optimizer.defaults[k] for k in ("lr", "momentum", "weight_decay")}

    # State (here: momentum buffers) is created lazily by the first step.
    out["state entries before the first step"] = len(optimizer.state)
    model(torch.randn(16, 4)).square().mean().backward()
    optimizer.step()
    out["state entries after the first step"] = len(optimizer.state)
    out["state keys of one parameter"] = list(optimizer.state[model[0].weight])

    # zero_grad() sets .grad to None by default: nothing to zero next time, and
    # a parameter that got no gradient is skipped instead of "updated" by zero
    # (which matters with momentum and weight decay).
    optimizer.zero_grad()
    out["grad after zero_grad()"] = model[0].weight.grad
    model(torch.randn(16, 4)).square().mean().backward()
    optimizer.zero_grad(set_to_none=False)
    out["grad after zero_grad(set_to_none=False)"] = float(model[0].weight.grad.abs().sum())

    # state_dict refers to parameters by position (0, 1, 2, ...), not by tensor,
    # so it can be loaded into an optimizer built over a fresh copy of the model
    # as long as the parameters are passed in the same order.
    saved = optimizer.state_dict()
    out["state_dict keys"] = list(saved)
    out["state_dict param ids"] = [group["params"] for group in saved["param_groups"]]

    clone = copy.deepcopy(model)
    fresh = torch.optim.SGD(
        [{"params": clone[0].parameters()}, {"params": clone[2].parameters()}], lr=1.0
    )
    fresh.load_state_dict(saved)
    # Hyperparameters come back with the state: the lr=1.0 above is overwritten.
    out["lrs after load_state_dict"] = [group["lr"] for group in fresh.param_groups]
    out["momentum buffer restored"] = bool(
        torch.equal(
            fresh.state[clone[0].weight]["momentum_buffer"],
            optimizer.state[model[0].weight]["momentum_buffer"],
        )
    )

    # Changing a hyperparameter by hand is just writing into the group dict;
    # this is all a learning-rate scheduler does (core/27).
    for group in optimizer.param_groups:
        group["lr"] *= 0.5
    out["lrs after halving by hand"] = [group["lr"] for group in optimizer.param_groups]
    return out


@demo("Per-parameter options: no weight decay on biases and norms")
def per_parameter_options(
    lr: float = 0.1, head_lr: float = 0.01, weight_decay: float = 0.5, steps: int = 10
) -> list[dict[str, Any]]:
    """Give groups of parameters their own learning rate and weight decay.

    Decaying biases and normalisation weights pulls them towards zero for no
    benefit (a LayerNorm weight wants to stay near 1), so the usual recipe
    decays matrices only. The gradients are set to zero here so that the only
    thing moving a parameter is its decay: the shrink factor can be checked
    exactly.
    """
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8), nn.Linear(8, 2))
    with torch.no_grad():
        for p in model.parameters():
            # Biases start at zero; random values give every parameter a norm to follow.
            p.normal_()
    head = model[2]
    # ndim >= 2 selects weight matrices (and conv kernels); biases and norm
    # parameters are 1-D.
    decay = [p for p in model[:2].parameters() if p.ndim >= 2]
    no_decay = [p for p in model[:2].parameters() if p.ndim < 2]
    optimizer = torch.optim.SGD(
        [
            {"params": decay},
            {"params": no_decay, "weight_decay": 0.0},
            # The head gets its own, smaller learning rate (as when fine-tuning).
            {"params": head.weight, "lr": head_lr},
            {"params": head.bias, "lr": head_lr, "weight_decay": 0.0},
        ],
        # Keyword arguments are the defaults for groups that do not override them.
        lr=lr,
        weight_decay=weight_decay,
    )
    names = {id(p): name for name, p in model.named_parameters()}
    before = {name: float(p.detach().norm()) for name, p in model.named_parameters()}
    for _ in range(steps):
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        optimizer.step()

    rows = []
    for index, group in enumerate(optimizer.param_groups):
        for p in group["params"]:
            name = names[id(p)]
            rows.append(
                {
                    "parameter": name,
                    "group": index,
                    "lr": group["lr"],
                    "weight_decay": group["weight_decay"],
                    "norm after / before": float(p.detach().norm()) / before[name],
                    # SGD adds weight_decay * p to the gradient, so with a zero
                    # gradient each step multiplies p by (1 - lr * weight_decay).
                    "expected (1 - lr*wd)^steps": (1 - group["lr"] * group["weight_decay"])
                    ** steps,
                }
            )
    return rows


@demo("Closures and LBFGS")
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


@demo("Step hooks and state-dict hooks")
def step_hooks() -> dict[str, Any]:
    """Run code around `step`, `state_dict` and `load_state_dict` without subclassing.

    Typical uses are profiling, counting steps and adapting old checkpoints.
    Hooks registered on an instance fire for that optimizer; the two global
    functions register hooks for every optimizer in the process.
    """
    p = nn.Parameter(torch.tensor([1.0, 2.0]))
    optimizer = torch.optim.SGD([p], lr=0.1)
    log: list[str] = []
    update_norms: list[float] = []
    previous: dict[str, torch.Tensor] = {}

    def remember(opt: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
        log.append("instance pre-step")
        previous["p"] = p.detach().clone()

    def measure(opt: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
        log.append("instance post-step")
        update_norms.append(float((p.detach() - previous["p"]).norm()))

    def tag_state(opt: torch.optim.Optimizer, state: dict) -> dict:
        log.append("state_dict post")
        # A post hook may return a replacement: here the checkpoint gets a version tag.
        return state | {"format_version": 2}

    def strip_tag(opt: torch.optim.Optimizer, state: dict) -> dict:
        log.append("load_state_dict pre")
        # The pre hook gets a shallow copy and can adapt an old or foreign
        # checkpoint before the optimizer reads it.
        return {k: v for k, v in state.items() if k != "format_version"}

    handles = [
        optimizer.register_step_pre_hook(remember),
        optimizer.register_step_post_hook(measure),
        # The global hooks are process-wide state, so removing them below is not optional.
        register_optimizer_step_pre_hook(lambda opt, args, kwargs: log.append("global pre-step")),
        register_optimizer_step_post_hook(lambda opt, args, kwargs: log.append("global post-step")),
        optimizer.register_state_dict_pre_hook(lambda opt: log.append("state_dict pre")),
        optimizer.register_state_dict_post_hook(tag_state),
        optimizer.register_load_state_dict_pre_hook(strip_tag),
        optimizer.register_load_state_dict_post_hook(
            lambda opt: log.append("load_state_dict post")
        ),
    ]
    try:
        p.square().sum().backward()
        optimizer.step()
        saved = optimizer.state_dict()
        optimizer.load_state_dict(saved)
    finally:
        for handle in handles:
            handle.remove()

    # A pre-step hook may also replace the arguments of step(). `args` starts
    # with the optimizer itself, so it is passed through unchanged.
    closure_calls = 0

    def closure() -> torch.Tensor:
        nonlocal closure_calls
        closure_calls += 1
        optimizer.zero_grad()
        loss = p.square().sum()
        loss.backward()
        return loss

    handle = optimizer.register_step_pre_hook(
        lambda opt, args, kwargs: (args, {"closure": closure})
    )
    try:
        returned = optimizer.step()  # called without a closure; the hook supplies one
    finally:
        handle.remove()

    log_length = len(log)
    optimizer.step()  # all hooks are gone: nothing is logged
    return {
        "order of calls": log,
        "update norm measured by the hooks": update_norms,
        "keys of the saved state": list(saved),
        "step() returned the injected closure's loss": float(returned.detach()),
        "closure calls": closure_calls,
        "log entries after removing the hooks": len(log) - log_length,
    }


def _train_briefly(
    cls: type[torch.optim.Optimizer], steps: int = 5, **options: Any
) -> torch.Tensor:
    """A few steps on a fixed tiny problem; returns all parameters as one vector."""
    g = torch.Generator().manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 12), nn.Tanh(), nn.Linear(12, 3))
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    x, y = torch.randn(32, 6, generator=g), torch.randn(32, 3, generator=g)
    optimizer = cls(model.parameters(), **options)
    with _one_thread():
        for _ in range(steps):
            optimizer.zero_grad()
            nn.functional.mse_loss(model(x), y).backward()
            optimizer.step()
    return torch.cat([p.detach().flatten() for p in model.parameters()])


@demo("Implementation flags: foreach, fused, differentiable, maximize, capturable")
def implementations() -> dict[str, Any]:
    """The same algorithm has up to three implementations, and they must agree.

    for-loop updates one tensor at a time, foreach batches all tensors into a
    few multi-tensor calls, fused does the whole update in one kernel. They are
    interchangeable in result; the choice is about speed and memory.
    """
    o = torch.optim
    classes = {
        "Adadelta": o.Adadelta,
        "Adafactor": o.Adafactor,
        "Adagrad": o.Adagrad,
        "Adam": o.Adam,
        "AdamW": o.AdamW,
        "Adamax": o.Adamax,
        "ASGD": o.ASGD,
        "LBFGS": o.LBFGS,
        "Muon": o.Muon,
        "NAdam": o.NAdam,
        "RAdam": o.RAdam,
        "RMSprop": o.RMSprop,
        "Rprop": o.Rprop,
        "SGD": o.SGD,
        "SparseAdam": o.SparseAdam,
    }
    flags = ("foreach", "fused", "differentiable", "maximize", "capturable")
    rows = []
    for name, cls in classes.items():
        accepted = inspect.signature(cls.__init__).parameters
        row: dict[str, Any] = {"algorithm": name} | {flag: flag in accepted for flag in flags}
        if "foreach" in accepted:
            # foreach=False forces the for-loop. With foreach=None, torch picks
            # foreach only on devices where it is known to be faster (CUDA and
            # other accelerators); on CPU the default is the for-loop.
            loop = _train_briefly(cls, foreach=False)
            row["max |foreach - for-loop|"] = float(
                (_train_briefly(cls, foreach=True) - loop).abs().max()
            )
            if "fused" in accepted:
                row["max |fused - for-loop|"] = float(
                    (_train_briefly(cls, fused=True) - loop).abs().max()
                )
        rows.append(row)

    # maximize=True flips the sign of the update: gradient ascent.
    up, down = nn.Parameter(torch.tensor(1.0)), nn.Parameter(torch.tensor(1.0))
    for p, maximize in ((up, True), (down, False)):
        optimizer = o.SGD([p], lr=0.1, maximize=maximize)
        p.square().backward()
        optimizer.step()

    # differentiable=True keeps the update in the autograd graph, so a later
    # loss can be differentiated with respect to the learning rate itself.
    lr = torch.tensor(0.1, requires_grad=True)
    w = torch.tensor([1.0, 2.0], requires_grad=True).clone()  # non-leaf: may be updated in place
    w.grad = 2 * w.detach()  # gradient of sum(w**2)
    o.SGD([w], lr=lr, differentiable=True).step()
    (hypergradient,) = torch.autograd.grad(w.square().sum(), lr)

    # capturable=True makes the step safe to capture in a CUDA graph or by
    # torch.compile. It is only allowed for parameters on an accelerator.
    device = pick_device()
    q = nn.Parameter(torch.tensor([1.0, 2.0], device=device))
    q.grad = torch.ones_like(q)
    try:
        o.Adam([q], lr=0.1, capturable=True).step()
        capturable = f"works on {device.type}"
    except AssertionError as err:
        capturable = f"refused on {device.type}: {err}"
    return {
        "flags": rows,
        "maximize: 1.0 after one step on x**2": {
            "maximize=True": float(up.detach()),
            "maximize=False": float(down.detach()),
        },
        "differentiable: d(loss after the step) / d(lr)": float(hypergradient),
        "capturable=True": capturable,
    }


@demo("Weight decay: Adam versus AdamW")
def adam_vs_adamw(lr: float = 0.01, weight_decay: float = 0.1, steps: int = 50) -> dict[str, Any]:
    """The same `weight_decay` number means two different things.

    Adam adds `weight_decay * w` to the gradient (L2 regularisation), and then
    divides by its running gradient scale like any other gradient. AdamW
    subtracts `lr * weight_decay * w` from the weight directly. With a loss
    gradient of zero the difference is stark: Adam shrinks the weight by about
    `lr` per step whatever `weight_decay` is, AdamW by the factor
    `1 - lr * weight_decay`.
    """

    def decay_only(make: Callable[[list[nn.Parameter]], torch.optim.Optimizer]) -> list[float]:
        w = nn.Parameter(torch.tensor([1.0]))
        optimizer = make([w])
        values = [1.0]
        for _ in range(steps):
            w.grad = torch.zeros_like(w)  # the loss does not depend on w at all
            optimizer.step()
            values.append(float(w.detach()))
        return values

    curves = {}
    for wd in (weight_decay, weight_decay / 100):
        curves[f"Adam, weight_decay={wd:g}"] = decay_only(
            lambda params, wd=wd: torch.optim.Adam(params, lr=lr, weight_decay=wd)
        )
        curves[f"AdamW, weight_decay={wd:g}"] = decay_only(
            lambda params, wd=wd: torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        )

    # Adam can also do the decoupled form; AdamW is exactly that.
    a = _train_briefly(torch.optim.AdamW, lr=lr, weight_decay=weight_decay)
    b = _train_briefly(
        torch.optim.Adam, lr=lr, weight_decay=weight_decay, decoupled_weight_decay=True
    )
    c = _train_briefly(torch.optim.Adam, lr=lr, weight_decay=weight_decay)
    return {
        "curves": curves,
        "final": {name: values[-1] for name, values in curves.items()},
        "AdamW closed form (1 - lr*wd)^steps": (1 - lr * weight_decay) ** steps,
        "Adam closed form, about 1 - lr*steps": 1 - lr * steps,
        "Adam(decoupled_weight_decay=True) equals AdamW": bool(torch.equal(a, b)),
        "max |Adam - AdamW| on a real problem": float((a - c).abs().max()),
    }


def functional_calls() -> dict[str, tuple[type[torch.optim.Optimizer], dict[str, Any], Callable]]:
    """For every algorithm: its class, the options used, and the matching functional call.

    Each function receives the parameters, their gradients and one state dict
    per parameter (the layout `Optimizer.state` uses), and shows which state
    tensors the algorithm needs and in what order the functional API takes them.
    """
    f = optim_functional
    o = torch.optim

    def col(states: list[dict], key: str) -> list[Any]:
        return [state.get(key) for state in states]

    lr = 0.01
    return {
        "sgd": (
            o.SGD,
            {"lr": lr, "momentum": 0.9},
            lambda p, g, s: f.sgd(
                p,
                g,
                col(s, "momentum_buffer"),
                weight_decay=0.0,
                momentum=0.9,
                lr=lr,
                dampening=0.0,
                nesterov=False,
                maximize=False,
            ),
        ),
        "adam": (
            o.Adam,
            {"lr": lr},
            lambda p, g, s: f.adam(
                p,
                g,
                col(s, "exp_avg"),
                col(s, "exp_avg_sq"),
                [],  # max_exp_avg_sqs is only read when amsgrad=True
                col(s, "step"),
                amsgrad=False,
                beta1=0.9,
                beta2=0.999,
                lr=lr,
                weight_decay=0.0,
                eps=1e-8,
                maximize=False,
            ),
        ),
        "adamw": (
            o.AdamW,
            {"lr": lr, "weight_decay": 0.01},
            lambda p, g, s: f.adamw(
                p,
                g,
                col(s, "exp_avg"),
                col(s, "exp_avg_sq"),
                [],
                col(s, "step"),
                amsgrad=False,
                beta1=0.9,
                beta2=0.999,
                lr=lr,
                weight_decay=0.01,
                eps=1e-8,
                maximize=False,
            ),
        ),
        "adamax": (
            o.Adamax,
            {"lr": lr},
            lambda p, g, s: f.adamax(
                p,
                g,
                col(s, "exp_avg"),
                col(s, "exp_inf"),
                col(s, "step"),
                eps=1e-8,
                beta1=0.9,
                beta2=0.999,
                lr=lr,
                weight_decay=0.0,
            ),
        ),
        "nadam": (
            o.NAdam,
            {"lr": lr},
            lambda p, g, s: f.nadam(
                p,
                g,
                col(s, "exp_avg"),
                col(s, "exp_avg_sq"),
                col(s, "mu_product"),
                col(s, "step"),
                beta1=0.9,
                beta2=0.999,
                lr=lr,
                weight_decay=0.0,
                momentum_decay=0.004,
                eps=1e-8,
            ),
        ),
        "radam": (
            o.RAdam,
            {"lr": lr},
            lambda p, g, s: f.radam(
                p,
                g,
                col(s, "exp_avg"),
                col(s, "exp_avg_sq"),
                col(s, "step"),
                beta1=0.9,
                beta2=0.999,
                lr=lr,
                weight_decay=0.0,
                eps=1e-8,
            ),
        ),
        "adagrad": (
            o.Adagrad,
            {"lr": lr},
            lambda p, g, s: f.adagrad(
                p,
                g,
                col(s, "sum"),
                col(s, "step"),
                lr=lr,
                weight_decay=0.0,
                lr_decay=0.0,
                eps=1e-10,
                maximize=False,
            ),
        ),
        "adadelta": (
            o.Adadelta,
            {"lr": 1.0},
            lambda p, g, s: f.adadelta(
                p,
                g,
                col(s, "square_avg"),
                col(s, "acc_delta"),
                col(s, "step"),
                lr=1.0,
                rho=0.9,
                eps=1e-6,
                weight_decay=0.0,
                maximize=False,
            ),
        ),
        "rmsprop": (
            o.RMSprop,
            {"lr": lr, "momentum": 0.9, "centered": True},
            lambda p, g, s: f.rmsprop(
                p,
                g,
                col(s, "square_avg"),
                col(s, "grad_avg"),
                col(s, "momentum_buffer"),
                col(s, "step"),
                lr=lr,
                alpha=0.99,
                eps=1e-8,
                weight_decay=0.0,
                momentum=0.9,
                centered=True,
            ),
        ),
        "rprop": (
            o.Rprop,
            {"lr": lr},
            lambda p, g, s: f.rprop(
                p,
                g,
                col(s, "prev"),
                col(s, "step_size"),
                col(s, "step"),
                step_size_min=1e-6,
                step_size_max=50,
                etaminus=0.5,
                etaplus=1.2,
            ),
        ),
        "asgd": (
            o.ASGD,
            {"lr": lr},
            lambda p, g, s: f.asgd(
                p,
                g,
                col(s, "ax"),
                col(s, "mu"),
                col(s, "eta"),
                col(s, "step"),
                lambd=1e-4,
                lr=lr,
                t0=1e6,
                alpha=0.75,
                weight_decay=0.0,
            ),
        ),
        "adafactor": (
            o.Adafactor,
            {"lr": lr},
            lambda p, g, s: f.adafactor(
                p,
                g,
                # A matrix has row_var and col_var, a vector has variance; the
                # entry that does not apply is None.
                col(s, "row_var"),
                col(s, "col_var"),
                col(s, "variance"),
                col(s, "step"),
                d=1.0,
                lr=lr,
                beta2_decay=-0.8,
                weight_decay=0.0,
                eps1=None,
                eps2=1e-3,
                maximize=False,
            ),
        ),
        "muon": (
            o.Muon,
            {"lr": lr},
            lambda p, g, s: f.muon(
                p,
                g,
                col(s, "momentum_buffer"),
                lr=lr,
                weight_decay=0.1,
                momentum=0.95,
                nesterov=True,
                ns_coefficients=(3.4445, -4.775, 2.0315),
                ns_steps=5,
                eps=1e-7,
                adjust_lr_fn=None,
                has_complex=False,
            ),
        ),
        "sparse_adam": (
            o.SparseAdam,
            {"lr": lr},
            lambda p, g, s: f.sparse_adam(
                p,
                g,
                col(s, "exp_avg"),
                col(s, "exp_avg_sq"),
                # The one functional API whose step counter is a Python int, so
                # the caller has to advance it.
                [state["step"] + 1 for state in s],
                eps=1e-8,
                beta1=0.9,
                beta2=0.999,
                lr=lr,
                maximize=False,
            ),
        ),
    }


@demo("The functional optimizer API (new in 2.15)")
def functional_api() -> dict[str, Any]:
    """torch.optim.functional: the update rules as functions over explicit state.

    The classes own their state and read `.grad`; the functions take lists of
    parameters, gradients and state tensors and update them in place. That is
    what you want when a system applies gradients it received from elsewhere, or
    stores state in a custom way. Each function is checked here against two
    steps of its class.
    """
    g = torch.Generator().manual_seed(0)
    rows = []
    for name, (cls, options, call) in functional_calls().items():
        # Muon takes matrices only; every other algorithm also gets a vector.
        shapes = [(4, 3)] if name == "muon" else [(4, 3), (5,)]
        params = [nn.Parameter(torch.randn(shape, generator=g)) for shape in shapes]
        grads = [[torch.randn(shape, generator=g) for shape in shapes] for _ in range(2)]
        if name == "sparse_adam":
            grads = [[t.to_sparse() for t in step] for step in grads]

        optimizer = cls(params, **options)
        for p, grad in zip(params, grads[0], strict=True):
            p.grad = grad.clone()
        optimizer.step()

        # Snapshot after step 1: the class has created the state, which is the
        # one thing the functional API leaves entirely to the caller.
        twins = [p.detach().clone() for p in params]
        states = [
            {k: (v.clone() if torch.is_tensor(v) else v) for k, v in optimizer.state[p].items()}
            for p in params
        ]

        for p, grad in zip(params, grads[1], strict=True):
            p.grad = grad.clone()
        optimizer.step()
        # Functional updates modify their arguments in place and are not meant
        # to be recorded by autograd.
        with torch.no_grad():
            call(twins, [t.clone() for t in grads[1]], states)

        difference = max(
            float((p.detach() - t).abs().max()) for p, t in zip(params, twins, strict=True)
        )
        rows.append(
            {
                "functional": f"torch.optim.functional.{name}",
                "class": cls.__name__,
                "state per parameter": ", ".join(k for k in states[0]),
                "max |class - functional| after step 2": difference,
            }
        )
    return {
        "rows": rows,
        "LBFGS": "has no functional form: its update is tied to repeated closure calls",
    }


@demo("AdamW with BF16 optimizer state")
def adamw_bf16_state() -> dict[str, Any]:
    """Keep AdamW's two moment buffers in bfloat16 while the weights stay float32.

    The moments are two extra copies of the model; halving them saves a third
    of the memory that weights plus optimizer state take. Only the fused CUDA
    kernel supports this mix of dtypes, so on other devices this demo does the
    float32 version of the same functional step and reports what the mixed call
    answers.
    """
    device = pick_device()
    torch.manual_seed(0)
    model = nn.Linear(16, 4, device=device)
    params = list(model.parameters())
    on_cuda = device.type == "cuda"
    # The documented combination: FP32 parameters and gradients, BF16 moments,
    # FP32 step counters on the same device, fused=True.
    moment_dtype = torch.bfloat16 if on_cuda else torch.float32

    def new_state(dtype: torch.dtype) -> list[dict[str, torch.Tensor]]:
        return [
            {
                "step": torch.zeros((), device=p.device, dtype=torch.float32),
                "exp_avg": torch.zeros_like(p, dtype=dtype),
                "exp_avg_sq": torch.zeros_like(p, dtype=dtype),
            }
            for p in params
        ]

    @torch.no_grad()
    def adamw_step(state: list[dict[str, torch.Tensor]], fused: bool | None) -> None:
        # Parameters without a gradient must be dropped from every list alike,
        # because the lists are matched by position.
        active = [(p, s) for p, s in zip(params, state, strict=True) if p.grad is not None]
        optim_functional.adamw(
            params=[p for p, _ in active],
            grads=[p.grad for p, _ in active],
            exp_avgs=[s["exp_avg"] for _, s in active],
            exp_avg_sqs=[s["exp_avg_sq"] for _, s in active],
            max_exp_avg_sqs=[],
            state_steps=[s["step"] for _, s in active],
            fused=fused,
            amsgrad=False,
            beta1=0.9,
            beta2=0.999,
            lr=1e-3,
            weight_decay=1e-2,
            eps=1e-8,
            maximize=False,
        )

    state = new_state(moment_dtype)
    before = model.weight.detach().clone()
    model(torch.randn(8, 16, device=device)).square().mean().backward()
    adamw_step(state, fused=True if on_cuda else None)

    mixed = "ran (fused CUDA kernel)"
    if not on_cuda:
        try:
            adamw_step(new_state(torch.bfloat16), fused=True)
            mixed = f"ran on {device.type}"
        except RuntimeError as err:
            mixed = f"refused on {device.type}: {err}"

    weights = sum(p.numel() * p.element_size() for p in params)
    return {
        "device": str(device),
        "moment dtype used": str(moment_dtype).removeprefix("torch."),
        "weights moved": bool((model.weight.detach() - before).abs().max() > 0),
        "step counter": float(state[0]["step"]),
        "BF16 moments with FP32 weights": mixed,
        "bytes: weights (float32)": weights,
        "bytes: two float32 moment buffers": 2 * weights,
        "bytes: two bfloat16 moment buffers": weights,
        "weights + state, relative to all-float32": (weights + weights) / (3 * weights),
    }


@demo("swap_in_optimizer_params_and_state")
def swap_in_state() -> dict[str, Any]:
    """Run an optimizer step on other tensors than the ones it was built with.

    The context manager temporarily replaces both the parameters and the state.
    `load_state_dict` could only replace the state. Inside, `step()` acts on the
    tensors you supplied; on exit the live optimizer is as it was. The docs use
    this to trace a step with fake tensors; here a what-if step is taken on a
    copy of the model.
    """
    torch.manual_seed(0)
    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    # The optimizer's state must exist before it can be swapped, so take one real step.
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    live_before = {name: p.detach().clone() for name, p in model.named_parameters()}

    # Stand-ins in named_parameters() order, with their own gradients and a
    # copy of the state in state_dict() layout.
    shadow = {name: nn.Parameter(torch.full_like(p, 5.0)) for name, p in model.named_parameters()}
    for p in shadow.values():
        p.grad = torch.ones_like(p)
    shadow_state = copy.deepcopy(optimizer.state_dict())

    with torch.optim.swap_in_optimizer_params_and_state(optimizer, shadow, shadow_state):
        sees_shadow = optimizer.param_groups[0]["params"][0] is shadow["weight"]
        optimizer.step()

    live_state = optimizer.state_dict()["state"][0]["momentum_buffer"]
    return {
        "inside: optimizer holds the swapped-in tensor": sees_shadow,
        # 5 - lr * (0.9 * 1 + 1): old momentum 1, new gradient 1.
        "shadow weight after the step": shadow["weight"].detach(),
        # In-place edits of the state reach the dict that was passed in.
        "shadow momentum buffer": shadow_state["state"][0]["momentum_buffer"],
        "live parameters unchanged": all(
            torch.equal(live_before[name], p) for name, p in model.named_parameters()
        ),
        "live momentum buffer unchanged": live_state,
        "after: optimizer holds the model's weight again": optimizer.param_groups[0]["params"][0]
        is model.weight,
    }


@demo("SparseAdam and sparse embedding gradients")
def sparse_adam(vocabulary: int = 12, dim: int = 4) -> dict[str, Any]:
    """Update only the embedding rows that a batch used.

    `nn.Embedding(sparse=True)` produces a sparse gradient that lists just the
    looked-up rows. SparseAdam updates those rows and their moments and leaves
    everything else alone. Dense Adam keeps moving every row it has ever seen,
    because the momentum of old gradients decays slowly: correct, but it costs a
    full pass over the table at every step.
    """
    torch.manual_seed(0)
    sparse_table = nn.Embedding(vocabulary, dim, sparse=True)
    dense_table = nn.Embedding(vocabulary, dim)
    dense_table.load_state_dict(sparse_table.state_dict())
    optimizers = {
        "SparseAdam": (sparse_table, torch.optim.SparseAdam(sparse_table.parameters(), lr=0.1)),
        "Adam": (dense_table, torch.optim.Adam(dense_table.parameters(), lr=0.1)),
    }
    batches = [torch.tensor([1, 3, 3, 7]), torch.tensor([2])]
    out: dict[str, Any] = {"batch 1 uses rows": [1, 3, 7], "batch 2 uses rows": [2]}
    moved: dict[str, torch.Tensor] = {}
    for name, (table, optimizer) in optimizers.items():
        for index, batch in enumerate(batches, start=1):
            before = table.weight.detach().clone()
            optimizer.zero_grad()
            table(batch).square().sum().backward()
            if index == 1:
                gradient = table.weight.grad
                out[f"{name}: gradient layout"] = str(gradient.layout)
                if gradient.is_sparse:
                    # Row 3 was looked up twice; coalesce() adds its two entries.
                    out["sparse gradient rows"] = gradient.coalesce().indices()[0].tolist()
            optimizer.step()
            change = (table.weight.detach() - before).abs().sum(dim=1)
            out[f"{name}: rows moved by step {index}"] = torch.nonzero(change).flatten().tolist()
            moved[f"{name}, step {index}"] = change
    out["moved"] = moved
    return out
