"""core/17 · torch.func transforms.

`torch.func` (the former functorch) offers function transforms in the style of
JAX: `grad` turns a function into its gradient function, `vmap` turns a function
of one sample into a function of a batch, and they compose. That composition
gives per-sample gradients, Jacobians, Hessians and model ensembles without
hand-written batching. The module is beta: it works, the API may still change.

Docs: https://docs.pytorch.org/docs/stable/func.html
      https://docs.pytorch.org/docs/stable/func.api.html
      https://docs.pytorch.org/docs/stable/func.ux_limitations.html
"""

from __future__ import annotations

import copy
import time
import warnings
from collections.abc import Callable
from typing import Any

import torch
import torch.autograd.forward_ad as fwAD
from torch import nn
from torch.func import (
    debug_unwrap,
    functional_call,
    functionalize,
    grad,
    grad_and_value,
    hessian,
    jacfwd,
    jacrev,
    jvp,
    linearize,
    rearrange,
    replace_all_batch_norm_modules_,
    stack_module_state,
    vjp,
    vmap,
)

from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/17",
    title="torch.func transforms",
    summary=(
        "Composable function transforms: grad, vjp, jvp, jacrev, jacfwd, hessian and "
        "vmap; calling modules functionally; per-sample gradients and model ensembles "
        "in one vectorized call; and the limits of the approach with their real errors."
    ),
    apis=(
        Api("torch.func.grad", stability="beta"),
        Api("torch.func.grad_and_value", stability="beta"),
        Api("torch.func.vjp", stability="beta"),
        Api("torch.func.jvp", stability="beta"),
        Api("torch.func.linearize", stability="beta"),
        Api("torch.func.jacrev", stability="beta"),
        Api("torch.func.jacfwd", stability="beta"),
        Api("torch.func.hessian", stability="beta"),
        Api("torch.func.vmap", stability="beta"),
        Api("torch.vmap", stability="beta"),
        Api("torch.func.functional_call", stability="beta"),
        Api("torch.func.stack_module_state", stability="beta"),
        Api("torch.func.functionalize", stability="beta"),
        Api("torch.func.replace_all_batch_norm_modules_", stability="beta"),
        Api("torch.func.debug_unwrap", stability="beta"),
        Api("torch.func.rearrange", stability="beta"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/stable/func.whirlwind.html",
        "https://docs.pytorch.org/docs/stable/func.api.html",
        "https://docs.pytorch.org/docs/stable/func.ux_limitations.html",
        "https://docs.pytorch.org/docs/stable/func.migrating.html",
    ),
)


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def _load_forward_ad() -> None:
    """Make torch load its forward-mode decompositions now, quietly.

    jvp, jacfwd and hessian use forward-mode AD. Its first use in a process
    triggers a lazy import through a deprecated internal path that prints a
    FutureWarning about torch.jit.script, unrelated to the code shown here.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with fwAD.dual_level():
            fwAD.make_dual(torch.zeros(1), torch.zeros(1))


def _wave(x: torch.Tensor) -> torch.Tensor:
    """R³ -> R², the same small function core/16 uses."""
    return torch.stack([x[0] * x[1], x[1].sin() * x[2]])


# ---------------------------------------------------------------------------
# Gradient transforms
# ---------------------------------------------------------------------------


@demo("grad and grad_and_value: functions in, gradient functions out")
def grad_transforms(point: float = 2.0) -> dict[str, Any]:
    """`torch.func.grad` compared with the `.backward()` way of thinking.

    No `requires_grad`, no `.grad` attribute, no graph to free: `grad(f)` is a
    new function. Because it is just a function, it can be transformed again.
    """
    x = torch.tensor([1.0, point, 3.0])

    def f(v: torch.Tensor) -> torch.Tensor:
        return (v**3).sum()

    def two_args(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a * b).sum()

    def with_aux(v: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # has_aux=True: the first output is differentiated, the second is
        # passed through untouched. Handy for returning predictions or logs.
        return (v**2).sum(), {"largest": v.max()}

    gradient, value = grad_and_value(f)(x)
    aux_grad, aux = grad(with_aux, has_aux=True)(x)
    return {
        "grad(f)(x) = 3x²": grad(f)(x),
        # One forward pass for both, instead of calling f a second time.
        "grad_and_value(f)(x)": (gradient, value),
        "x.requires_grad afterwards": x.requires_grad,
        "argnums=(0, 1) differentiates both arguments": grad(two_args, argnums=(0, 1))(x, 2 * x),
        "has_aux=True returns (gradient, aux)": (aux_grad, aux),
        # Nesting transforms is how higher derivatives are written: d²/dt² t³ = 6t.
        "grad(grad(t³))(point)": grad(grad(lambda t: t**3))(torch.tensor(point)),
        "grad of a non-scalar function": _error(lambda: grad(lambda v: v * 2)(x)),
    }


@demo("vjp, jvp and linearize")
def products() -> dict[str, Any]:
    """Reverse- and forward-mode products as functions, for f(x) = [x0·x1, sin(x1)·x2].

    `vjp` returns a function that maps a vector in output space back to input
    space (one backward pass per call); `jvp` pushes one input direction
    forward. `linearize` is the choice when many directions go through the same
    point: it records the linear map once.
    """
    _load_forward_ad()
    x = torch.tensor([1.0, 2.0, 3.0])
    jacobian = jacrev(_wave)(x)
    u = torch.tensor([1.0, -1.0])
    v = torch.tensor([1.0, 0.0, 2.0])

    output, vjp_fn = vjp(_wave, x)
    _, tangent = jvp(_wave, (x,), (v,))
    with warnings.catch_warnings():
        # linearize traces the function with torch.fx; its constant folding
        # emits an internal UserWarning that says nothing about our code.
        warnings.simplefilter("ignore", UserWarning)
        _, jvp_fn = linearize(_wave, x)
        # The traced linear map is reused: no second evaluation of sin, cos, ...
        columns = torch.stack([jvp_fn(e) for e in torch.eye(3)], dim=1)
    return {
        "f(x)": output,
        "vjp_fn(u) = uᵀ·J": vjp_fn(u)[0],
        "u @ jacobian": u @ jacobian,
        "jvp(f, (x,), (v,)) = J·v": tangent,
        "jacobian @ v": jacobian @ v,
        "linearize: jvp_fn applied to each basis vector": columns,
        "... equals the Jacobian": bool(torch.allclose(columns, jacobian)),
    }


@demo("jacrev or jacfwd: choose by the shape of the function")
def jacobians(inputs: int = 4, outputs: int = 12) -> dict[str, Any]:
    """The Jacobian of tanh(W·x) by reverse and by forward mode.

    Both are vmap over a product: jacrev runs one vjp per output, jacfwd one jvp
    per input. They return the same matrix; pick the one that needs fewer
    passes, so jacfwd for tall Jacobians (more outputs than inputs) and jacrev
    for wide ones.
    """
    _load_forward_ad()
    g = torch.Generator().manual_seed(0)
    w = torch.randn(outputs, inputs, generator=g)
    x = torch.randn(inputs, generator=g)

    def f(v: torch.Tensor) -> torch.Tensor:
        return torch.tanh(w @ v)

    def timed(fn: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, float]:
        start = time.perf_counter()
        result = fn()
        return result, (time.perf_counter() - start) * 1e3

    by_reverse, reverse_ms = timed(lambda: jacrev(f)(x))
    by_forward, forward_ms = timed(lambda: jacfwd(f)(x))
    # chunk_size bounds memory: only that many vjps are batched at a time.
    chunked = jacrev(f, chunk_size=2)(x)
    # A second-order composition: the Jacobian of the Jacobian.
    second = jacfwd(jacrev(f))(x)
    return {
        "jacobian": by_reverse,
        "shape (outputs, inputs)": tuple(by_reverse.shape),
        "jacrev and jacfwd agree": bool(torch.allclose(by_reverse, by_forward, atol=1e-6)),
        "jacrev(chunk_size=2) agrees": bool(torch.allclose(chunked, by_reverse, atol=1e-6)),
        "batched passes: jacrev (one per output)": outputs,
        "batched passes: jacfwd (one per input)": inputs,
        "the better fit for this shape": (
            "jacfwd" if inputs < outputs else "jacrev" if outputs < inputs else "either"
        ),
        "jacfwd(jacrev(f))(x).shape": tuple(second.shape),
        "milliseconds, one noisy call each": {
            "jacrev": round(reverse_ms, 2),
            "jacfwd": round(forward_ms, 2),
        },
    }


@demo("functional_call: a module as a function of its parameters")
def functional_modules() -> dict[str, Any]:
    """Run a module with parameters you pass in, without touching the module.

    Transforms differentiate functions with respect to their arguments, but a
    module hides its parameters inside itself. `functional_call(module, params,
    args)` makes them an argument.
    """
    torch.manual_seed(0)
    model = nn.Linear(3, 2)
    x = torch.tensor([1.0, 2.0, 3.0])
    params = {name: p.detach() for name, p in model.named_parameters()}
    zeros = {name: torch.zeros_like(p) for name, p in params.items()}

    def loss(p: dict[str, torch.Tensor], inp: torch.Tensor) -> torch.Tensor:
        return functional_call(model, p, (inp,)).pow(2).sum()

    grads = grad(loss)(params, x)
    model(x).pow(2).sum().backward()

    class Tied(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.first = nn.Linear(2, 2, bias=False)
            self.second = nn.Linear(2, 2, bias=False)
            # One Parameter under two names, as in an embedding shared with
            # the output layer of a language model.
            self.second.weight = self.first.weight

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.first(inp) + self.second(inp)

    tied = Tied()
    new_first = {"first.weight": torch.eye(2)}
    both = {"first.weight": torch.eye(2), "second.weight": torch.zeros(2, 2)}
    ones = torch.ones(2)
    return {
        "with the module's own parameters": functional_call(model, params, (x,)),
        "model(x)": model(x).detach(),
        "with zeros for every parameter": functional_call(model, zeros, (x,)),
        "the module itself is unchanged": bool(model.weight.abs().sum() > 0),
        # Several dicts are merged, e.g. parameters and buffers kept apart.
        "two dicts (weight from one, bias from the other)": functional_call(
            model, ({"weight": zeros["weight"]}, {"bias": torch.ones(2)}), (x,)
        ),
        "grad w.r.t. the dict has the same keys": sorted(grads),
        "... and equals .backward()": bool(torch.allclose(grads["weight"], model.weight.grad)),
        "strict=True with a wrong key": _error(
            lambda: functional_call(
                model, {"weight": zeros["weight"], "oops": x}, (x,), strict=True
            )
        ),
        # tie_weights=True (default): a tied weight stays tied, so replacing
        # first.weight replaces second.weight too: eye·1 + eye·1 = 2.
        "tied weights, new first.weight, tie_weights=True": functional_call(
            tied, new_first, (ones,)
        ),
        # False: only the name that was given changes; `second` keeps the old one.
        "... differs from that with tie_weights=False": not torch.equal(
            functional_call(tied, new_first, (ones,), tie_weights=False),
            functional_call(tied, new_first, (ones,)),
        ),
        "different values for both tied names": _error(
            lambda: functional_call(tied, both, (ones,))
        ),
        "... with tie_weights=False (eye·1 + 0·1)": functional_call(
            tied, both, (ones,), tie_weights=False
        ),
    }


@demo("The Hessian of a small MLP")
def mlp_hessian(hidden: int = 3, seed: int = 0) -> dict[str, Any]:
    """Second derivatives of a loss with respect to every parameter of a network.

    `hessian(f)` is `jacfwd(jacrev(f))`. Given a dict of parameters it returns a
    dict of dicts of blocks; here the blocks are assembled into one matrix so
    the structure between layers can be seen.
    """
    _load_forward_ad()
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, 1))
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(16, 2, generator=g)
    y = torch.randn(16, 1, generator=g)
    params = {name: p.detach() for name, p in model.named_parameters()}

    def loss(p: dict[str, torch.Tensor]) -> torch.Tensor:
        return (functional_call(model, p, (x,)) - y).pow(2).mean()

    blocks = hessian(loss)(params)
    sizes = {name: p.numel() for name, p in params.items()}
    # blocks[a][b] has shape (*shape_a, *shape_b): flatten each to 2-D and tile.
    full = torch.cat(
        [
            torch.cat([blocks[a][b].reshape(sizes[a], sizes[b]) for b in params], dim=1)
            for a in params
        ]
    )
    composed = jacfwd(jacrev(loss))(params)
    last = list(params)[-1]
    return {
        "hessian": full,
        "parameter blocks (name: count)": sizes,
        "symmetric": bool(torch.allclose(full, full.T, atol=1e-6)),
        "hessian == jacfwd(jacrev(loss))": bool(
            torch.allclose(blocks[last][last], composed[last][last], atol=1e-6)
        ),
        # The output layer is linear, so the loss is quadratic in its bias:
        # d²/db² mean((.. + b - y)²) = 2 exactly.
        "d²loss / d(output bias)²": float(blocks[last][last].squeeze()),
    }


# ---------------------------------------------------------------------------
# vmap
# ---------------------------------------------------------------------------


@demo("vmap: write the function for one sample")
def vmap_basics() -> list[dict[str, Any]]:
    """`in_dims`, `out_dims`, nesting and `chunk_size`, as input and output shapes.

    vmap adds a batch dimension to every operation inside the function, so the
    loop runs in C instead of Python. The function itself never sees the batch.
    """
    a = torch.arange(6.0).reshape(2, 3)
    x = torch.arange(3.0)
    y = torch.ones(4)
    rows = []

    def show(call: str, result: torch.Tensor, why: str) -> None:
        rows.append({"call": call, "output shape": tuple(result.shape), "meaning": why})

    show("vmap(torch.dot)(A, A)", vmap(torch.dot)(a, a), "dot of each row with itself")
    # None in in_dims: that argument is not batched, every call gets all of it.
    show(
        "vmap(f, in_dims=(0, None))(A, x)",
        vmap(lambda row, vec: row * vec.sum(), in_dims=(0, None))(a, x),
        "A is mapped over, x is shared",
    )
    show(
        "vmap(f, in_dims=1)(A)",
        vmap(lambda col: col * 2, in_dims=1)(a),
        "map over columns; the batch comes out in front",
    )
    show(
        "vmap(f, in_dims=1, out_dims=1)(A)",
        vmap(lambda col: col * 2, in_dims=1, out_dims=1)(a),
        "out_dims puts the batch back where it was",
    )
    outer = vmap(vmap(torch.mul, in_dims=(None, 0)), in_dims=(0, None))
    show("vmap(vmap(mul, (None, 0)), (0, None))(x, y)", outer(x, y), "outer product by nesting")
    # chunk_size trades speed for memory: the batch is processed in pieces.
    show(
        "vmap(f, chunk_size=1)(A)",
        vmap(lambda row: row.sum(), chunk_size=1)(a),
        "same result, one sample at a time",
    )
    # Inputs may be nested containers; in_dims mirrors their structure.
    show(
        "vmap(f, in_dims=({'a': 0, 'b': None},))(dict)",
        vmap(lambda d: d["a"] * d["b"], in_dims=({"a": 0, "b": None},))({"a": a, "b": x}),
        "dict input, only 'a' batched",
    )
    rows.append(
        {
            "call": "torch.vmap is torch.func.vmap",
            "output shape": None,
            "meaning": str(torch.vmap is vmap),
        }
    )
    return rows


@demo("Randomness inside vmap")
def vmap_randomness(mode: str = "error") -> dict[str, Any]:
    """What `randomness="error" | "different" | "same"` does to a random call.

    Under vmap one call to `torch.rand` stands for a whole batch of calls, and
    torch cannot guess whether each sample should get its own draw. So the
    default refuses, and you choose.
    """
    torch.manual_seed(0)

    def noisy(sample: torch.Tensor) -> torch.Tensor:
        return sample + torch.rand(())

    try:
        result: Any = vmap(noisy, randomness=mode)(torch.zeros(5)).tolist()
    except RuntimeError as err:
        result = f"RuntimeError: {err}"
    return {
        "mode": mode,
        "vmap(lambda s: s + torch.rand(()))(zeros(5))": result,
        "distinct values in the batch": len(set(result)) if isinstance(result, list) else None,
        # Dropout is the usual place this matters: "different" gives every
        # sample its own mask, "same" reuses one mask for the whole batch.
        "use": {
            "error": "default: refuse, so the choice is explicit",
            "different": "independent draw per sample (per-sample dropout masks)",
            "same": "one draw shared by the batch (same mask for an ensemble)",
        }[mode],
    }


@demo("Per-sample gradients: vmap(grad(f))")
def per_sample_gradients(batch: int = 8, seed: int = 0) -> dict[str, Any]:
    """The gradient of each sample's loss, three ways.

    `.backward()` on a batch gives the sum over samples. Differential privacy,
    influence estimates and gradient-noise studies need each sample's gradient.
    The loop is the obvious way, the Jacobian of the loss vector the naive
    vectorized way, and `vmap(grad(loss_of_one_sample))` the efficient one.
    """
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, 4, generator=g)
    y = torch.randn(batch, 1, generator=g)
    params = {name: p.detach() for name, p in model.named_parameters()}

    def sample_loss(p: dict[str, torch.Tensor], xi: torch.Tensor, yi: torch.Tensor) -> torch.Tensor:
        # Written for ONE sample; the module still wants a batch dimension.
        prediction = functional_call(model, p, (xi.unsqueeze(0),))
        return (prediction - yi.unsqueeze(0)).pow(2).mean()

    def norms(grads: dict[str, torch.Tensor]) -> torch.Tensor:
        flat = torch.cat([grads[name].reshape(batch, -1) for name in params], dim=1)
        return flat.norm(dim=1)

    start = time.perf_counter()
    # Parameters are shared (None), samples are mapped over (0).
    vectorized = vmap(grad(sample_loss), in_dims=(None, 0, 0))(params, x, y)
    vmap_ms = (time.perf_counter() - start) * 1e3

    start = time.perf_counter()
    looped: dict[str, list[torch.Tensor]] = {name: [] for name in params}
    for i in range(batch):
        model.zero_grad()
        (model(x[i : i + 1]) - y[i : i + 1]).pow(2).mean().backward()
        for name, p in model.named_parameters():
            looped[name].append(p.grad.clone())
    by_loop = {name: torch.stack(parts) for name, parts in looped.items()}
    loop_ms = (time.perf_counter() - start) * 1e3

    def all_losses(p: dict[str, torch.Tensor]) -> torch.Tensor:
        return (functional_call(model, p, (x,)) - y).pow(2).mean(dim=1)

    start = time.perf_counter()
    # Naive: treat the losses as a vector function and take its full Jacobian.
    # Every one of the `batch` backward passes runs over the whole batch,
    # although sample i only ever influences loss i.
    naive = jacrev(all_losses)(params)
    naive_ms = (time.perf_counter() - start) * 1e3

    model.zero_grad()
    (model(x) - y).pow(2).mean().backward()
    first = next(iter(params))
    return {
        "norms": {
            "vmap(grad)": norms(vectorized).tolist(),
            "Python loop": norms(by_loop).tolist(),
            "jacrev of the loss vector": norms(naive).tolist(),
        },
        "shapes from vmap(grad)": {name: tuple(t.shape) for name, t in vectorized.items()},
        "vmap equals the loop": all(
            torch.allclose(vectorized[name], by_loop[name], atol=1e-6) for name in params
        ),
        "the naive Jacobian equals the loop": all(
            torch.allclose(naive[name], by_loop[name], atol=1e-6) for name in params
        ),
        # The ordinary batch gradient is the average of the per-sample ones.
        "mean of per-sample gradients equals the batch gradient": bool(
            torch.allclose(
                vectorized[first].mean(0), dict(model.named_parameters())[first].grad, atol=1e-6
            )
        ),
        "milliseconds, one noisy call each": {
            "vmap(grad)": round(vmap_ms, 2),
            "Python loop": round(loop_ms, 2),
            "jacrev of the loss vector": round(naive_ms, 2),
        },
    }


@demo("Model ensembling: stack_module_state + vmap")
def ensemble(members: int = 5, steps: int = 200, seed: int = 0) -> dict[str, Any]:
    """Train and evaluate several networks as one batched computation.

    `stack_module_state` stacks the parameters of equally shaped models along a
    new first dimension. `vmap` over that dimension then runs all members at
    once: here both the training step (`vmap(grad_and_value(loss))`) and the
    final prediction, which is compared with a plain loop over the models.
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    x = torch.linspace(-3, 3, 40).unsqueeze(1)
    y = torch.sin(x) + 0.1 * torch.randn(40, 1, generator=g)
    models = [nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1)) for _ in range(members)]
    params, buffers = stack_module_state(models)
    # The stacked tensors come back as leaves that require grad, for use with
    # an optimizer. torch.func.grad does not need the flag, and without it the
    # update below does not record an autograd graph.
    params = {name: p.detach() for name, p in params.items()}
    # One member's skeleton tells functional_call the architecture. On the
    # "meta" device it holds no data, so its own weights cannot be used by mistake.
    skeleton = copy.deepcopy(models[0]).to("meta")

    def loss(p: dict[str, torch.Tensor], inp: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (functional_call(skeleton, (p, buffers), (inp,)) - target).pow(2).mean()

    def predict(p: dict[str, torch.Tensor], inp: torch.Tensor) -> torch.Tensor:
        return functional_call(skeleton, (p, buffers), (inp,))

    step = vmap(grad_and_value(loss), in_dims=(0, None, None))
    grid = torch.linspace(-5, 5, 101).unsqueeze(1)
    threads = torch.get_num_threads()
    try:
        # The tensors are tiny. With several threads torch splits the batched
        # matrix products across them, and the hand-over costs far more than
        # the arithmetic, especially on a busy machine.
        torch.set_num_threads(1)
        for _ in range(steps):
            # One call returns every member's gradients, stacked like params.
            grads, _losses = step(params, x, y)
            params = {name: p - 0.1 * grads[name] for name, p in params.items()}
        losses = vmap(loss, in_dims=(0, None, None))(params, x, y)
        start = time.perf_counter()
        together = vmap(predict, in_dims=(0, None))(params, grid)
        vmap_ms = (time.perf_counter() - start) * 1e3
    finally:
        torch.set_num_threads(threads)

    # The reference: put each member's weights back and call the models in turn.
    for i, model in enumerate(models):
        model.load_state_dict({name: p[i] for name, p in params.items()})
    start = time.perf_counter()
    with torch.no_grad():
        one_by_one = torch.stack([model(grid) for model in models])
    loop_ms = (time.perf_counter() - start) * 1e3
    return {
        "x": grid.squeeze(1).tolist(),
        "predictions": {f"member {i}": together[i].squeeze(1).tolist() for i in range(members)},
        "mean": together.mean(0).squeeze(1).tolist(),
        "data": (x.squeeze(1).tolist(), y.squeeze(1).tolist()),
        "stacked parameter shapes": {name: tuple(p.shape) for name, p in params.items()},
        "final loss per member": [round(v, 4) for v in losses.tolist()],
        "vmap output equals the loop": bool(torch.allclose(together, one_by_one, atol=1e-5)),
        "max difference": float((together - one_by_one).abs().max()),
        "milliseconds, one noisy call each": {
            "vmap over members": round(vmap_ms, 2),
            "Python loop over models": round(loop_ms, 2),
        },
    }


# ---------------------------------------------------------------------------
# Making code transformable
# ---------------------------------------------------------------------------


@demo("functionalize: removing mutation")
def functionalize_demo(remove: str = "mutations") -> dict[str, Any]:
    """Rewrite a function that mutates tensors into one that does not.

    Transforms and compilers reason about pure functions. `functionalize`
    replaces every in-place operation by its out-of-place twin and re-derives
    the views that depended on it. The traced programs before and after show
    exactly what changed.
    """
    from torch.fx.experimental.proxy_tensor import make_fx

    def f(a: torch.Tensor) -> torch.Tensor:
        b = a.clone()
        view = b.view(-1)
        # Writing through the view changes `b` as well.
        view.add_(1)
        return b * 2

    def mutates_input(a: torch.Tensor) -> torch.Tensor:
        a.add_(1)
        return a.sin()

    example = torch.zeros(2, 2)
    before = make_fx(f)(example).code.strip()
    after = make_fx(functionalize(f, remove=remove))(example).code.strip()
    seen = torch.zeros(2)
    out = functionalize(mutates_input)(seen)
    return {
        "before": before,
        "after": after,
        "add_ in the program before / after": ("add_" in before, "add_" in after),
        # "mutations_and_views" also turns view into view_copy, for backends
        # that have no notion of aliasing at all.
        "view_copy in the program after": "view_copy" in after,
        "same result": bool(torch.equal(functionalize(f, remove=remove)(example), f(example))),
        # A mutation of an input is still visible to the caller: it is
        # applied once, at the end, by copying the new value back.
        "input after functionalize(mutates_input)(zeros)": seen,
        "its output": out,
    }


@demo("BatchNorm under vmap: replace_all_batch_norm_modules_")
def batch_norm_under_vmap() -> dict[str, Any]:
    """Why BatchNorm breaks vmap, and the one-line patch.

    BatchNorm updates its running mean and variance in place. Under vmap the
    update would have to write a batch of statistics into a buffer that holds
    one. `replace_all_batch_norm_modules_` switches the running statistics off,
    so the layer normalises with the current batch only.
    """
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))
    groups = torch.randn(5, 6, 3)
    refusal = _error(lambda: vmap(net)(groups))

    patched = copy.deepcopy(net)
    # In place (trailing underscore) and returns the same module.
    returned = replace_all_batch_norm_modules_(patched)
    out = vmap(patched)(groups)
    loop = torch.stack([patched(group) for group in groups])
    return {
        "vmap over a model with BatchNorm": refusal,
        "returns the module it patched": returned is patched,
        "running_mean after the patch": patched[1].running_mean,
        "track_running_stats after the patch": patched[1].track_running_stats,
        "vmap output shape": tuple(out.shape),
        "equals a loop over the groups": bool(torch.allclose(out, loop, atol=1e-6)),
    }


@demo("Limits of the transforms, with their real errors")
def limits() -> dict[str, Any]:
    """What `vmap` and `grad` cannot transform, and the rewrite for each.

    The transforms run your Python once with special tensors standing in for a
    whole batch (or for a value plus its derivative). Anything that needs one
    concrete number, or that changes a tensor the transform does not know
    about, cannot work.
    """
    x = torch.tensor([-1.0, 2.0, -3.0])
    batch = torch.ones(2, 3)
    seen: dict[str, str] = {}

    def branch(v: torch.Tensor) -> torch.Tensor:
        # `if` needs a single True or False, but v stands for a whole batch.
        return v if v > 0 else -v

    captured = torch.zeros(3)

    def write_into_captured(row: torch.Tensor) -> torch.Tensor:
        # `captured` is not an argument, so the transform never wrapped it:
        # it holds one row, and `row` stands for a batch of them.
        captured.copy_(row)
        return captured.sum()

    def peek(v: torch.Tensor) -> torch.Tensor:
        # print() shows the wrapper; debug_unwrap shows the tensor inside.
        # For debugging only: computing with the unwrapped value is undefined.
        seen["repr inside vmap"] = repr(v).split("(")[0]
        seen["debug_unwrap inside vmap"] = str(debug_unwrap(v))
        return v * 2

    errors = {
        "data-dependent control flow under vmap": _error(lambda: vmap(branch)(x)),
        ".item() under vmap": _error(lambda: vmap(lambda v: v.item())(x)),
        "in-place write into a captured tensor under vmap": _error(
            lambda: vmap(write_into_captured)(batch)
        ),
        "the same under grad": _error(lambda: grad(write_into_captured)(x)),
        "an operation with a data-dependent output shape": _error(
            lambda: vmap(lambda row: row.nonzero())(batch)
        ),
        "batch sizes that differ between arguments": _error(
            lambda: vmap(torch.add)(torch.ones(3), torch.ones(4))
        ),
    }
    vmap(peek)(x)
    return {
        "errors": errors,
        # The rewrite for control flow: compute both branches, select with where.
        "torch.where instead of if": vmap(lambda v: torch.where(v > 0, v, -v))(x),
        # The rewrite for mutation: build a new tensor and return it.
        "out-of-place instead of copy_": vmap(lambda row: (torch.zeros(3) + row).sum())(batch),
        **seen,
    }


@demo("rearrange: einops notation without einops")
def rearrange_demo(patch: int = 2) -> list[dict[str, Any]]:
    """`torch.func.rearrange`, a built-in version of `einops.rearrange`.

    One pattern string names every axis and says where it goes, replacing
    chains of permute, reshape and stack whose intent is hard to read back.
    """
    images = torch.arange(2 * 4 * 6 * 3.0).reshape(2, 4, 6, 3)
    rows = []
    for pattern, lengths in (
        ("b h w c -> b c h w", {}),
        ("b h w c -> b (h w c)", {}),
        ("b h w c -> (b h) w c", {}),
        ("b (h p) (w q) c -> b h w (p q c)", {"p": patch, "q": patch}),
    ):
        try:
            # Axes in parentheses are merged (right side) or split (left side);
            # a split needs one of the two lengths given by keyword.
            shape: Any = tuple(rearrange(images, pattern, **lengths).shape)
        except Exception as err:
            # A patch size that does not divide the image is refused.
            shape = f"{type(err).__name__}: {err}"
        rows.append({"pattern": pattern, "lengths": str(lengths or ""), "output shape": shape})
    as_channels_first = rearrange(images, "b h w c -> b c h w")
    rows.append(
        {
            "pattern": "b h w c -> b c h w",
            "lengths": "equals permute(0, 3, 1, 2)",
            "output shape": bool(torch.equal(as_channels_first, images.permute(0, 3, 1, 2))),
        }
    )
    return rows
