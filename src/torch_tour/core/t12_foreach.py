"""core/12 · Foreach operations.

An optimizer step touches every parameter tensor of a model, often hundreds of
small ones. Written as a Python loop, each tensor costs one interpreter
round trip and, on a GPU, one kernel launch. `torch.foreach` applies one
operation to a whole list of tensors in one call; on accelerators it can fuse
the list into a few kernels. It became a public module in 2.15 and is beta.

Docs: https://docs.pytorch.org/docs/2.15/foreach.html
      https://docs.pytorch.org/docs/2.15/torch.html#foreach-operations
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from torch_tour.env import pick_device
from torch_tour.registry import Api, Topic, demo

FE = torch.foreach

TOPIC = Topic(
    id="core/12",
    title="Foreach operations",
    summary=(
        "torch.foreach applies one operation to a list of tensors: unary, binary and "
        "pointwise ops, reductions, matmul, copies, each with its in-place variant. A "
        "gallery runs all 90 functions; SGD with momentum and Adam are rebuilt from them "
        "and checked against torch.optim."
    ),
    apis=(
        # Every name of torch.foreach.__all__: the gallery calls each one.
        *(Api(f"torch.foreach.{name}", stability="beta") for name in sorted(FE.__all__)),
        Api("torch.optim.SGD"),
        Api("torch.optim.Adam"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/foreach.html",
        "https://docs.pytorch.org/docs/2.15/torch.html#foreach-operations",
        "https://docs.pytorch.org/docs/2.15/optim.html#algorithms",
    ),
)


def _small_list(seed: int = 0) -> list[torch.Tensor]:
    """Three tensors of different shapes with values in (0.1, 0.9).

    That range is inside the domain of every unary function in the module
    (acos and asin need [-1, 1]; log, rsqrt and lgamma need positive input).
    """
    g = torch.Generator().manual_seed(seed)
    return [0.1 + 0.8 * torch.rand(shape, generator=g) for shape in ((3,), (2, 2), (4,))]


@demo("One call for a whole list")
def foreach_basics(scale: float = 3.0) -> dict[str, Any]:
    """`torch.foreach.add(inputs, other)` means `[torch.add(x, other) for x in inputs]`.

    The list may mix shapes. The result is a tuple; the in-place variants
    return the very list (or tuple) that was passed in, after changing it.
    """
    inputs = [torch.ones(2), torch.arange(3.0), torch.zeros(1, 2)]
    loop = tuple(torch.add(x, scale) for x in inputs)
    result = FE.add(inputs, scale)
    out: dict[str, Any] = {
        "inputs": [x.tolist() for x in inputs],
        "foreach.add(inputs, scale)": [x.tolist() for x in result],
        "type of the result": type(result).__name__,
        "same as the Python loop": all(
            torch.equal(a, b) for a, b in zip(loop, result, strict=True)
        ),
        "result shapes": [tuple(x.shape) for x in result],
    }
    before = [x.data_ptr() for x in inputs]
    returned = FE.mul_(inputs, scale)
    out |= {
        # In place: no new tensors, the same storage, the same list object.
        "mul_ returns the inputs list itself": returned is inputs,
        "storage unchanged by mul_": before == [x.data_ptr() for x in inputs],
        "inputs after mul_(inputs, scale)": [x.tolist() for x in inputs],
    }
    # Every required operand is positional-only and every option keyword-only,
    # so the call reads like the ordinary op and cannot silently mix them up.
    try:
        FE.add(inputs=inputs, other=1.0)  # type: ignore[call-arg]
    except TypeError as err:
        out["foreach.add(inputs=..., other=...)"] = "TypeError: " + str(err)
    for name, call in {
        "foreach.add([], 1.0)": lambda: FE.add([], 1.0),
        "foreach.add(inputs, [1.0, 2.0])  (3 tensors, 2 scalars)": lambda: FE.add(
            inputs, [1.0, 2.0]
        ),
    }.items():
        try:
            call()
        except RuntimeError as err:
            out[name] = "RuntimeError: " + str(err)
    # The private spelling is the same ATen operator and stays available.
    out["torch._foreach_add(inputs, 1.0) equals foreach.add"] = all(
        torch.equal(a, b)
        for a, b in zip(torch._foreach_add(inputs, 1.0), FE.add(inputs, 1.0), strict=True)
    )
    return out


@demo("Second operands: scalar, scalar list, tensor list, 0-D tensor")
def operand_forms(alpha: float = 2.0) -> list[dict[str, Any]]:
    """The forms the second operand of a binary foreach op can take.

    A scalar is shared by every position; a list (of scalars or tensors)
    gives each position its own operand and must have the same length.
    Which forms an op accepts is listed in its docstring.
    """
    inputs = [torch.ones(2), torch.full((3,), 2.0)]
    others = [torch.tensor([10.0, 20.0]), torch.tensor([1.0, 2.0, 3.0])]
    forms: dict[str, Callable[[], tuple[torch.Tensor, ...]]] = {
        "add(inputs, 5)": lambda: FE.add(inputs, 5),
        "add(inputs, [5, 50])  (scalar list)": lambda: FE.add(inputs, [5, 50]),
        f"add(inputs, tensor list, alpha={alpha})": lambda: FE.add(inputs, others, alpha=alpha),
        # A shared 0-D tensor: pass alpha explicitly to select the Tensor
        # overload. Without it the docs say the tensor may be read back to the
        # host as a Python number (a device sync on a GPU).
        "add(inputs, tensor(5.), alpha=1)  (shared 0-D tensor)": lambda: FE.add(
            inputs, torch.tensor(5.0), alpha=1
        ),
        # alpha only exists for tensor operands, as for torch.add.
        f"add(inputs, 5, alpha={alpha})": lambda: FE.add(inputs, 5, alpha=alpha),
        # A packed 1-D tensor of per-position scalars is accepted where the
        # docs list it, e.g. the `value` of addcmul, but not as add's `other`.
        "add(inputs, tensor([5., 50.]))": lambda: FE.add(inputs, torch.tensor([5.0, 50.0])),
        "addcmul(inputs, inputs, inputs, value=tensor([5., 50.]))": lambda: FE.addcmul(
            inputs, inputs, inputs, value=torch.tensor([5.0, 50.0])
        ),
        "maximum(inputs, 1.5)": lambda: FE.maximum(inputs, 1.5),
        "pow(2.0, inputs)  (scalar base, list of exponents)": lambda: FE.pow(2.0, inputs),
        "lerp(inputs, others, 0.25)": lambda: FE.lerp(inputs, others, 0.25),
    }
    rows = []
    for form, call in forms.items():
        try:
            result: Any = [x.tolist() for x in call()]
        except (RuntimeError, TypeError) as err:
            result = f"{type(err).__name__}: " + str(err).splitlines()[0][:80]
        rows.append({"call": form, "result": str(result)})
    return rows


def _gallery_calls() -> dict[str, tuple[str, Callable[[list[torch.Tensor]], Any], Callable]]:
    """name -> (kind, foreach call on a list, reference for one tensor).

    The reference is the ordinary torch operation the docs say each foreach
    function applies at every position.
    """
    calls: dict[str, tuple[str, Callable[[list[torch.Tensor]], Any], Callable]] = {}

    # Each function is listed by name, in-place twin included (a trailing _).
    unary = """
        abs abs_ acos acos_ asin asin_ atan atan_ ceil ceil_ cos cos_ cosh cosh_
        erf erf_ erfc erfc_ exp exp_ expm1 expm1_ floor floor_ frac frac_
        lgamma lgamma_ log log_ log10 log10_ log1p log1p_ log2 log2_ neg neg_
        reciprocal reciprocal_ round round_ rsqrt rsqrt_ sigmoid sigmoid_
        sign sign_ sin sin_ sinh sinh_ sqrt sqrt_ tan tan_ tanh tanh_ trunc trunc_
    """
    for name in unary.split():
        kind = "unary, in place" if name.endswith("_") else "unary"
        op = getattr(torch, name.removesuffix("_"))
        calls[name] = (kind, lambda xs, n=name: getattr(FE, n)(xs), op)

    half = 0.5
    binary_refs = {
        "add": lambda x: torch.add(x, half),
        "sub": lambda x: torch.sub(x, half),
        "mul": lambda x: torch.mul(x, half),
        "div": lambda x: torch.div(x, half),
        "clamp_min": lambda x: torch.clamp(x, min=half),
        "clamp_max": lambda x: torch.clamp(x, max=half),
        "minimum": lambda x: torch.minimum(x, torch.tensor(half)),
        "maximum": lambda x: torch.maximum(x, torch.tensor(half)),
        "pow": lambda x: torch.pow(x, half),
    }
    binary = """
        add add_ sub sub_ mul mul_ div div_ clamp_min clamp_min_ clamp_max clamp_max_
        minimum minimum_ maximum maximum_ pow pow_
    """
    for name in binary.split():
        base = name.removesuffix("_")
        kind = "binary" if base == name else "binary, in place"
        calls[name] = (kind, lambda xs, n=name: getattr(FE, n)(xs, half), binary_refs[base])

    # The three-operand ops take lists for their tensor operands; here the
    # list is reused, so the reference uses the same tensor three times.
    pointwise_refs = {
        "addcmul": lambda x: torch.addcmul(x, x, x, value=half),
        "addcdiv": lambda x: torch.addcdiv(x, x, x, value=half),
        "lerp": lambda x: torch.lerp(x, x * 2, half),
    }
    pointwise_calls = {
        "addcmul": lambda xs, f: f(xs, xs, xs, value=half),
        "addcdiv": lambda xs, f: f(xs, xs, xs, value=half),
        "lerp": lambda xs, f: f(xs, [x * 2 for x in xs], half),
    }
    for name in ["addcmul", "addcmul_", "addcdiv", "addcdiv_", "lerp", "lerp_"]:
        base = name.removesuffix("_")
        kind = "pointwise" if base == name else "pointwise, in place"
        calls[name] = (
            kind,
            lambda xs, n=name, c=pointwise_calls[base]: c(xs, getattr(FE, n)),
            pointwise_refs[base],
        )

    calls |= {
        "max": ("reduction", lambda xs: FE.max(xs), lambda x: x.max()),
        "norm": ("reduction", lambda xs: FE.norm(xs), lambda x: torch.linalg.vector_norm(x)),
        # mm multiplies each matrix by its partner. Here each x as a row times
        # x as a column: a 1 x 1 matrix holding the sum of squares.
        "mm": (
            "matrix",
            lambda xs: FE.mm([x.reshape(1, -1) for x in xs], [x.reshape(-1, 1) for x in xs]),
            lambda x: torch.mm(x.reshape(1, -1), x.reshape(-1, 1)),
        ),
        "clone": ("copy", lambda xs: FE.clone(xs), lambda x: x.clone()),
        "copy_": (
            "copy, in place",
            lambda xs: FE.copy_(xs, [x * 0 + 7 for x in xs]),
            lambda x: x * 0 + 7,
        ),
        "zero_": ("fill, in place", lambda xs: FE.zero_(xs), torch.zeros_like),
    }
    return calls


@demo("Gallery: every function in torch.foreach")
def foreach_gallery(seed: int = 0) -> list[dict[str, Any]]:
    """Call all 90 functions of `torch.foreach.__all__` on a list of three tensors.

    Each row checks the result against a Python loop over the ordinary torch
    function, which is the definition the docs give. In-place variants work
    on a fresh copy of the list, so every row starts from the same input.
    """
    calls = _gallery_calls()
    # The module's own list decides what must be covered; the check catches
    # a function added to (or removed from) torch.foreach in a later release.
    missing = sorted(set(FE.__all__) - set(calls))
    extra = sorted(set(calls) - set(FE.__all__))
    if missing or extra:
        raise RuntimeError(f"gallery out of date: missing {missing}, unknown {extra}")
    rows = []
    for name in FE.__all__:
        kind, call, reference = calls[name]
        inputs = _small_list(seed)
        originals = [x.clone() for x in inputs]
        result = call(inputs)
        expected = [reference(x) for x in originals]
        rows.append(
            {
                "function": f"torch.foreach.{name}",
                "kind": kind,
                "result shapes": str([tuple(r.shape) for r in result]),
                # The in-place ones hand back the input list itself.
                "returns inputs": result is inputs,
                "equals the loop": all(
                    torch.allclose(r, e, equal_nan=True)
                    for r, e in zip(result, expected, strict=True)
                ),
            }
        )
    return rows


def _model(seed: int) -> nn.Module:
    # nn.Linear draws its initial weights from the global generator. fork_rng
    # restores that generator afterwards, so seeding here changes nothing outside.
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return nn.Sequential(
            nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1)
        )


def _gradients(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.zero_grad(set_to_none=True)
    loss = nn.functional.mse_loss(model(x), y)
    loss.backward()
    return loss.item()


@demo("SGD with momentum and Adam written with torch.foreach")
def optimizers_from_foreach(
    steps: int = 30, lr: float = 0.01, momentum: float = 0.9, seed: int = 0
) -> dict[str, Any]:
    """Re-implement two optimizer steps with list operations and compare with torch.optim.

    This is how torch.optim's own `foreach=True` code path is built (it calls
    the private `torch._foreach_*` spellings of the same operators). Each
    update below is a handful of calls for the whole parameter list. By
    default (`foreach=None`) torch.optim takes that path only when every
    parameter is on CUDA, XPU, MTIA or a PrivateUse1 device; on CPU it loops.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(64, 4, generator=g)
    y = (x[:, :1] * x[:, 1:2]).sin()

    # --- SGD with momentum (dampening 0, no Nesterov, no weight decay) ---
    reference, mine = _model(seed), _model(seed)
    sgd = torch.optim.SGD(reference.parameters(), lr=lr, momentum=momentum)
    params = list(mine.parameters())
    buffers: list[torch.Tensor] | None = None
    sgd_loss = []
    for _ in range(steps):
        sgd_loss.append(_gradients(reference, x, y))
        sgd.step()
        _gradients(mine, x, y)
        grads = [p.grad for p in params]
        with torch.no_grad():
            if buffers is None:
                # The first step starts the momentum buffer at the gradient itself.
                buffers = list(FE.clone(grads))
            else:
                # buf = momentum * buf + grad
                FE.mul_(buffers, momentum)
                FE.add_(buffers, grads)
            # p = p - lr * buf
            FE.add_(params, buffers, alpha=-lr)
    sgd_error = max(
        float((a - b).detach().abs().max())
        for a, b in zip(reference.parameters(), params, strict=True)
    )

    # --- Adam (no weight decay, no amsgrad) ---
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    reference, mine = _model(seed), _model(seed)
    adam = torch.optim.Adam(reference.parameters(), lr=lr, betas=(beta1, beta2), eps=eps)
    params = list(mine.parameters())
    exp_avg = [torch.zeros_like(p) for p in params]
    exp_avg_sq = [torch.zeros_like(p) for p in params]
    adam_loss = []
    for step in range(1, steps + 1):
        adam_loss.append(_gradients(reference, x, y))
        adam.step()
        _gradients(mine, x, y)
        grads = [p.grad for p in params]
        with torch.no_grad():
            # m = beta1 * m + (1 - beta1) * g, written as a lerp toward g.
            FE.lerp_(exp_avg, grads, 1 - beta1)
            # v = beta2 * v + (1 - beta2) * g * g
            FE.mul_(exp_avg_sq, beta2)
            FE.addcmul_(exp_avg_sq, grads, grads, value=1 - beta2)
            # Bias correction undoes the pull toward the zero start values.
            step_size = lr / (1 - beta1**step)
            denom = FE.sqrt(exp_avg_sq)
            FE.div_(denom, (1 - beta2**step) ** 0.5)
            FE.add_(denom, eps)
            # p = p - step_size * m / denom
            FE.addcdiv_(params, exp_avg, denom, value=-step_size)
    adam_error = max(
        float((a - b).detach().abs().max())
        for a, b in zip(reference.parameters(), params, strict=True)
    )
    return {
        "loss": {"SGD with momentum": sgd_loss, "Adam": adam_loss},
        "parameter tensors": len(params),
        "SGD: largest |difference| to torch.optim.SGD": sgd_error,
        "Adam: largest |difference| to torch.optim.Adam": adam_error,
    }


@demo("Python loop versus foreach: timing over many small tensors", fast={"repeats": 20})
def loop_vs_foreach(
    tensor_size: int = 16, repeats: int = 200, device: str = "auto"
) -> list[dict[str, Any]]:
    """Time `x += 0.1 * y` over a list of tensors, as a loop and as one foreach call.

    The work per tensor is tiny, so the loop's cost is almost all per-call
    overhead. Timings on a shared machine are noisy and only reported.
    """
    target = pick_device(device)

    def sync() -> None:
        # Accelerator calls are asynchronous: wait before reading the clock.
        if target.type != "cpu":
            torch.accelerator.synchronize()

    rows = []
    for count in (10, 100, 1000):
        g = torch.Generator().manual_seed(count)
        xs = [torch.randn(tensor_size, generator=g).to(target) for _ in range(count)]
        ys = [torch.randn(tensor_size, generator=g).to(target) for _ in range(count)]

        def loop(xs=xs, ys=ys) -> None:
            for a, b in zip(xs, ys, strict=True):
                a.add_(b, alpha=0.1)

        def foreach(xs=xs, ys=ys) -> None:
            FE.add_(xs, ys, alpha=0.1)

        timings = {}
        for name, fn in (("loop", loop), ("foreach", foreach)):
            fn()  # warm-up
            sync()
            # Fewer repeats for long lists keeps the demo well under a second.
            reps = max(2, repeats * 100 // count)
            start = time.perf_counter()
            for _ in range(reps):
                fn()
            sync()
            timings[name] = (time.perf_counter() - start) / reps * 1e6
        rows.append(
            {
                "tensors": count,
                "device": str(target),
                "loop (µs per step)": round(timings["loop"], 1),
                "foreach (µs per step)": round(timings["foreach"], 1),
                "loop / foreach": round(timings["loop"] / timings["foreach"], 2),
            }
        )
    return rows
