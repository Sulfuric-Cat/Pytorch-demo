"""core/15 · Custom Function and gradient checking.

`torch.autograd.Function` is how you give autograd a derivative it cannot derive
itself: for an operation implemented outside torch, for a deliberately "wrong"
gradient such as the straight-through estimator, or for a cheaper or more stable
formula. A hand-written backward is easy to get subtly wrong, so the topic ends
with `gradcheck`, which compares it against finite differences.

Docs: https://docs.pytorch.org/docs/stable/autograd.html#function
      https://docs.pytorch.org/docs/stable/notes/extending.html
      https://docs.pytorch.org/docs/stable/notes/extending.func.html
      https://docs.pytorch.org/docs/stable/notes/gradcheck.html
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import torch
import torch.autograd.forward_ad as fwAD
from torch.autograd import Function
from torch.autograd.function import (
    BackwardCFunction,
    FunctionCtx,
    FunctionMeta,
    InplaceFunction,
    NestedIOFunction,
    once_differentiable,
)
from torch.autograd.gradcheck import GradcheckError, gradcheck, gradgradcheck

from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/15",
    title="Custom Function and gradient checking",
    summary=(
        "Writing your own differentiable operation with torch.autograd.Function: the "
        "context object, non-differentiable and in-place outputs, double backward, "
        "forward mode and vmap support, and proving the result right with gradcheck."
    ),
    apis=(
        Api("torch.autograd.Function"),
        Api("torch.autograd.Function.forward"),
        Api("torch.autograd.Function.backward"),
        Api("torch.autograd.Function.jvp"),
        Api("torch.autograd.Function.vmap"),
        Api("torch.autograd.Function.setup_context"),
        Api("torch.autograd.function.FunctionCtx"),
        Api("torch.autograd.function.FunctionCtx.save_for_backward"),
        Api("torch.autograd.function.FunctionCtx.mark_non_differentiable"),
        Api("torch.autograd.function.FunctionCtx.set_materialize_grads"),
        Api("torch.autograd.function.FunctionCtx.mark_dirty"),
        Api("torch.autograd.function.FunctionCtx.input_grad_buffers"),
        Api("torch.autograd.function.BackwardCFunction"),
        Api("torch.autograd.function.BackwardCFunction.save_for_forward"),
        Api("torch.autograd.function.BackwardCFunction.set_output_grad_dtype"),
        Api("torch.autograd.function.once_differentiable"),
        Api("torch.autograd.function.FunctionMeta"),
        Api("torch.autograd.function.InplaceFunction"),
        Api("torch.autograd.function.NestedIOFunction"),
        Api("torch.autograd.gradcheck.gradcheck"),
        Api("torch.autograd.gradcheck.gradgradcheck"),
        Api("torch.autograd.gradcheck.GradcheckError"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/stable/notes/extending.html",
        "https://docs.pytorch.org/docs/stable/notes/extending.func.html",
        "https://docs.pytorch.org/docs/stable/notes/gradcheck.html",
    ),
)


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


# ---------------------------------------------------------------------------
# Anatomy
# ---------------------------------------------------------------------------


@demo("Anatomy of a custom Function")
def function_anatomy(k: float = 0.5) -> dict[str, Any]:
    """y = exp(k·x) with a hand-written derivative, and what autograd does with it.

    `forward` computes with plain tensors (nothing inside it is recorded),
    `backward` receives dL/dy and must return dL/d(input) for every input of
    forward. `ctx` carries whatever backward needs from the forward pass.
    """
    seen: dict[str, Any] = {}

    class ScaledExp(Function):
        @staticmethod
        def forward(ctx, x, scale):
            y = torch.exp(scale * x)
            # Tensors go through save_for_backward so that autograd can check
            # they were not modified in place and can free them after backward.
            # Plain Python values may be stored as attributes.
            ctx.save_for_backward(y)
            ctx.scale = scale
            seen["type(ctx)"] = type(ctx).__name__
            seen["ctx.needs_input_grad"] = ctx.needs_input_grad
            return y

        @staticmethod
        def backward(ctx, grad_output):
            (y,) = ctx.saved_tensors
            # One return value per forward input. `scale` is a float: None.
            return grad_output * ctx.scale * y, None

    x = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64, requires_grad=True)
    # Functions are never instantiated: `apply` is the call.
    y = ScaledExp.apply(x, k)
    (ours,) = torch.autograd.grad(y.sum(), x)
    (builtin,) = torch.autograd.grad(torch.exp(k * x).sum(), x)

    class Affine(Function):
        @staticmethod
        def forward(ctx, x, w, b):
            ctx.save_for_backward(x, w)
            return x * w + b

        @staticmethod
        def backward(ctx, grad_output):
            x, w = ctx.saved_tensors
            computed = []
            grad_x = grad_w = grad_b = None
            # needs_input_grad says which inputs want a gradient at all.
            # Skipping the others saves work, e.g. for frozen parameters.
            if ctx.needs_input_grad[0]:
                grad_x = grad_output * w
                computed.append("x")
            if ctx.needs_input_grad[1]:
                grad_w = grad_output * x
                computed.append("w")
            if ctx.needs_input_grad[2]:
                grad_b = grad_output
                computed.append("b")
            seen["gradients Affine.backward computed"] = computed
            return grad_x, grad_w, grad_b

    data = torch.ones(3, dtype=torch.float64)
    w = torch.full((3,), 2.0, dtype=torch.float64, requires_grad=True)
    frozen_b = torch.zeros(3, dtype=torch.float64)
    Affine.apply(data, w, frozen_b).sum().backward()
    return {
        "y.grad_fn": y.grad_fn.name(),
        # The ctx in forward IS the graph node that later runs backward.
        "type(ctx) in forward": seen["type(ctx)"],
        "ctx is a BackwardCFunction and a FunctionCtx": (
            isinstance(y.grad_fn, BackwardCFunction),
            isinstance(y.grad_fn, FunctionCtx),
        ),
        "ctx.needs_input_grad for (x, scale)": seen["ctx.needs_input_grad"],
        "gradient from our backward": ours,
        "gradient of torch.exp(k * x)": builtin,
        "Affine(data, w, frozen_b): gradients computed": seen["gradients Affine.backward computed"],
        "w.grad": w.grad,
    }


# ---------------------------------------------------------------------------
# Worked examples
# ---------------------------------------------------------------------------


@demo("Worked example: the straight-through estimator")
def straight_through(levels: int = 4, steps: int = 60, lr: float = 0.2) -> dict[str, Any]:
    """Quantise in forward, pretend it was the identity in backward.

    Rounding has derivative zero almost everywhere, so nothing behind it can
    learn. The straight-through estimator (STE) passes the gradient through
    unchanged: biased, but it points the right way. This is how quantisation-
    aware training and hard discrete choices are trained.
    """

    class RoundSTE(Function):
        @staticmethod
        def forward(ctx, x, levels):
            return torch.round(x * levels) / levels

        @staticmethod
        def backward(ctx, grad_output):
            # The whole trick: d(round)/dx is replaced by 1.
            return grad_output, None

    def builtin(x: torch.Tensor, levels: int) -> torch.Tensor:
        return torch.round(x * levels) / levels

    x = torch.linspace(0, 1, 201, requires_grad=True)
    quantised = RoundSTE.apply(x, levels)
    (ste_grad,) = torch.autograd.grad(quantised.sum(), x)
    (true_grad,) = torch.autograd.grad(builtin(x, levels).sum(), x)

    # Learn a value through the quantiser: minimise (q(p) - target)².
    target = 0.8
    paths: dict[str, list[float]] = {}
    for name, quantiser in (("straight-through", RoundSTE.apply), ("torch.round", builtin)):
        p = torch.tensor(0.1, requires_grad=True)
        path = [p.item()]
        for _ in range(steps):
            loss = (quantiser(p, levels) - target) ** 2
            (grad,) = torch.autograd.grad(loss, p)
            with torch.no_grad():
                p -= lr * grad
            path.append(p.item())
        paths[name] = path
    return {
        "x": x.detach().tolist(),
        "curves": {
            "forward: round(x·L)/L": quantised.detach().tolist(),
            "backward with STE": ste_grad.tolist(),
            "backward of torch.round": true_grad.tolist(),
        },
        "paths": paths,
        "target": target,
        "final p with STE": paths["straight-through"][-1],
        "final p with torch.round": paths["torch.round"][-1],
    }


@demo("Worked example: an op that clips the gradient passing through it")
def clipped_gradient(limit: float = 1.0) -> dict[str, Any]:
    """Identity in forward, clamp in backward.

    Placed in front of a layer it bounds the gradient that layer receives, per
    element and at one chosen place in the network, unlike
    `clip_grad_norm_`, which rescales all parameter gradients at once.
    """

    class ClipGrad(Function):
        @staticmethod
        def forward(ctx, x, limit):
            ctx.limit = limit
            # A fresh view makes the output a tensor of its own. Returning
            # the input object itself is the convention for in-place Functions
            # (see mark_dirty below).
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output.clamp(-ctx.limit, ctx.limit), None

    x = torch.linspace(-3, 3, 121, requires_grad=True)
    # d/dx of x²/2 is x, so the gradient arriving at the op is x itself.
    (plain,) = torch.autograd.grad((x**2 / 2).sum(), x)
    (clipped,) = torch.autograd.grad((ClipGrad.apply(x, limit) ** 2 / 2).sum(), x)
    return {
        "x": x.detach().tolist(),
        "curves": {
            "gradient without the op": plain.tolist(),
            f"with ClipGrad(limit={limit})": clipped.tolist(),
        },
        "forward is the identity": bool(torch.equal(ClipGrad.apply(x, limit), x)),
        "largest |gradient| after clipping": float(clipped.abs().max()),
    }


# ---------------------------------------------------------------------------
# Context methods
# ---------------------------------------------------------------------------


@demo("Telling autograd about outputs: non-differentiable, undefined, and gradient dtype")
def output_marks() -> dict[str, Any]:
    """`mark_non_differentiable`, `set_materialize_grads` and `set_output_grad_dtype`.

    A Function with several outputs has to say which of them carry gradients,
    and can choose how the gradients of unused outputs arrive in backward.
    """
    seen: dict[str, Any] = {}

    class Sort(Function):
        @staticmethod
        def forward(ctx, x):
            values, index = x.sort()
            # Integer indices cannot carry a gradient. Marking the output keeps
            # requires_grad False on it and saves the engine from tracking it.
            ctx.mark_non_differentiable(index)
            ctx.save_for_backward(index)
            return values, index

        @staticmethod
        def backward(ctx, grad_values, grad_index):
            (index,) = ctx.saved_tensors
            # Route each sorted position's gradient back to where it came from.
            return torch.zeros_like(grad_values).index_add_(0, index, grad_values)

    x = torch.tensor([3.0, 1.0, 2.0], requires_grad=True)
    values, index = Sort.apply(x)
    (values * torch.tensor([1.0, 10.0, 100.0])).sum().backward()

    def two_outputs(materialize: bool) -> type[Function]:
        class Split(Function):
            @staticmethod
            def forward(ctx, x):
                # False: an output nobody used arrives as None instead of a
                # tensor of zeros that backward would add and multiply for nothing.
                ctx.set_materialize_grads(materialize)
                return x * 2, x * 3

            @staticmethod
            def backward(ctx, g_double, g_triple):
                seen[materialize] = (
                    "None" if g_double is None else str(g_double.tolist()),
                    "None" if g_triple is None else str(g_triple.tolist()),
                )
                total = torch.zeros(2)
                if g_double is not None:
                    total = total + 2 * g_double
                if g_triple is not None:
                    total = total + 3 * g_triple
                return total

        return Split

    for flag in (True, False):
        double, _triple = two_outputs(flag).apply(torch.ones(2, requires_grad=True))
        double.sum().backward()

    class Double(Function):
        @staticmethod
        def forward(ctx, x):
            # The engine casts the incoming gradient to this dtype before
            # calling backward, e.g. to run an expensive backward in float32.
            ctx.set_output_grad_dtype(torch.float32)
            return x * 2

        @staticmethod
        def backward(ctx, grad_output):
            seen["dtype"] = str(grad_output.dtype)
            return grad_output * 2

    x64 = torch.ones(2, dtype=torch.float64, requires_grad=True)
    (grad64,) = torch.autograd.grad(Double.apply(x64).sum(), x64)
    return {
        "Sort: values.requires_grad, index.requires_grad": (
            values.requires_grad,
            index.requires_grad,
        ),
        "Sort: gradient routed back through the permutation": x.grad,
        "grads seen by backward, materialize_grads=True": seen[True],
        "grads seen by backward, materialize_grads=False": seen[False],
        "set_output_grad_dtype(float32): backward received": seen["dtype"],
        "... while the input and its gradient are": str(grad64.dtype),
    }


@demo("In-place Functions and mark_dirty")
def inplace_function() -> dict[str, Any]:
    """A Function that modifies its input must say so with `ctx.mark_dirty`.

    Autograd tracks in-place changes through version counters and by rewriting
    the graph of the modified tensor. A custom Function changes memory behind
    its back, so the declaration is what keeps the correctness checks working.
    """

    class AddOne(Function):
        @staticmethod
        def forward(ctx, x):
            x.add_(1)
            ctx.mark_dirty(x)
            # A dirty input must be returned as it is, the same object.
            return x

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output

    class AddOneUndeclared(Function):
        @staticmethod
        def forward(ctx, x):
            x.add_(1)
            return x

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output

    leaf = torch.tensor([1.0, 2.0], requires_grad=True)

    work = leaf.clone()
    out = AddOne.apply(work)
    declared = {
        "output is the input object": out is work,
        "grad_fn of the modified tensor": work.grad_fn.name(),
    }

    def stale() -> None:
        work = leaf.clone()
        square = work * work  # MulBackward0 saves `work` as it is now
        AddOne.apply(work)
        square.sum().backward()

    work = leaf.clone()
    out = AddOneUndeclared.apply(work)
    undeclared = {
        "output is the input object": out is work,
        # The tensor was changed, but its history still says "clone".
        "grad_fn of the modified tensor": work.grad_fn.name(),
    }
    return {
        "with mark_dirty": declared,
        "without mark_dirty": undeclared,
        "mark_dirty lets the engine catch a stale saved tensor": _error(stale),
        "in-place on a leaf that requires grad": _error(lambda: AddOne.apply(leaf)),
    }


@demo("Double backward and once_differentiable")
def double_backward() -> dict[str, Any]:
    """Second derivatives of x³ through three versions of the same backward.

    A backward written with differentiable torch operations can itself be
    differentiated. One that leaves torch (NumPy, `.detach()`) cannot, and then
    gives a wrong second derivative without any error. `once_differentiable`
    turns that silent mistake into a loud one.
    """

    class Cube(Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x**3

        @staticmethod
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            # Ordinary differentiable operations: with create_graph=True they
            # are recorded, and that record is the second derivative.
            return grad_output * 3 * x**2

    class CubeNumpy(Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x**3

        @staticmethod
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            # The local derivative is computed outside autograd's view.
            return grad_output * torch.from_numpy(3 * x.detach().numpy() ** 2)

    class CubeOnce(Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x**3

        @staticmethod
        @once_differentiable
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            return grad_output * torch.from_numpy(3 * x.detach().numpy() ** 2)

    x = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)

    def penalty_gradient(fn: type[Function]) -> torch.Tensor:
        # A gradient penalty: differentiate the squared norm of a gradient.
        y = (fn.apply(x) ** 2).sum()
        (g,) = torch.autograd.grad(y, x, create_graph=True)
        x.grad = None
        (g**2).sum().backward()
        return x.grad

    # y = x⁶, g = 6x⁵, d/dx of g² = 2·g·g' = 360·x⁹.
    exact = 360 * x.detach() ** 9
    return {
        "exact d/dx (dy/dx)²": exact,
        "differentiable backward": penalty_gradient(Cube),
        "backward through NumPy (no error, wrong)": penalty_gradient(CubeNumpy),
        "the same with @once_differentiable": _error(lambda: penalty_gradient(CubeOnce)),
        "gradgradcheck(Cube)": gradgradcheck(Cube.apply, (x,)),
        "gradgradcheck(CubeNumpy, raise_exception=False)": gradgradcheck(
            CubeNumpy.apply, (x,), raise_exception=False
        ),
    }


@demo("Forward mode and vmap support: setup_context, jvp, generate_vmap_rule")
def transforms_support() -> dict[str, Any]:
    """What a Function needs before forward-mode AD and `torch.func` accept it.

    `torch.func` transforms require the newer layout: `forward` without `ctx`
    and a separate `setup_context`. Forward mode needs a `jvp` staticmethod,
    and `vmap` needs either `generate_vmap_rule = True` or a `vmap` staticmethod.
    """
    seen: dict[str, Any] = {}

    class OldStyle(Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x**3

        @staticmethod
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            return grad_output * 3 * x**2

    class Cube(Function):
        # The Function is built from torch operations only, so torch can derive
        # its batching rule by vmapping forward, backward and jvp themselves.
        generate_vmap_rule = True

        @staticmethod
        def forward(x):
            return x**3

        @staticmethod
        def setup_context(ctx, inputs, output):
            (x,) = inputs
            ctx.save_for_backward(x)
            # jvp reads ctx.saved_tensors too, but only finds what was also
            # saved for forward mode.
            ctx.save_for_forward(x)

        @staticmethod
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            return grad_output * 3 * x**2

        @staticmethod
        def jvp(ctx, x_tangent):
            (x,) = ctx.saved_tensors
            # Forward mode pushes a tangent through: dy = 3x² · dx.
            return x_tangent * 3 * x**2

    class CubeManualVmap(Function):
        @staticmethod
        def forward(x):
            return x**3

        @staticmethod
        def setup_context(ctx, inputs, output):
            ctx.save_for_backward(*inputs)

        @staticmethod
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            return grad_output * 3 * x**2

        @staticmethod
        def vmap(info, in_dims, x):
            # A hand-written batching rule: x arrives with its batch dimension
            # at in_dims[0]. Return the output and where its batch dimension is.
            seen["vmap info"] = f"batch_size={info.batch_size}, in_dims={in_dims}"
            return CubeManualVmap.apply(x), in_dims[0]

    class NoVmapRule(CubeManualVmap):
        vmap = Function.vmap

    x = torch.tensor([1.0, 2.0], dtype=torch.float64)
    ones = torch.ones_like(x)
    batch = torch.arange(6.0, dtype=torch.float64).reshape(3, 2)
    with warnings.catch_warnings():
        # torch loads forward-mode decompositions through a deprecated internal
        # path the first time a dual tensor is made; that is not our warning.
        warnings.simplefilter("ignore", FutureWarning)
        with fwAD.dual_level():
            dual = fwAD.make_dual(x, ones)
            tangent = fwAD.unpack_dual(Cube.apply(dual)).tangent
        func_jvp = torch.func.jvp(Cube.apply, (x,), (ones,))[1]
        results = {
            "errors": {
                "torch.func.vmap over a Function with forward(ctx, ...)": _error(
                    lambda: torch.func.vmap(OldStyle.apply)(x)
                ),
                "vmap with neither generate_vmap_rule nor vmap": _error(
                    lambda: torch.func.vmap(NoVmapRule.apply)(x)
                ),
                "forward mode without a jvp staticmethod": _error(
                    lambda: torch.func.jvp(CubeManualVmap.apply, (x,), (ones,))
                ),
            },
            "forward-mode tangent through Cube.jvp": tangent,
            "torch.func.jvp(Cube.apply, ...)": func_jvp,
            "vmap(grad(Cube.apply)) with generate_vmap_rule": torch.func.vmap(
                torch.func.grad(Cube.apply)
            )(x),
            "vmap(CubeManualVmap.apply)(3x2 batch)": torch.func.vmap(CubeManualVmap.apply)(batch),
            "gradcheck(Cube, check_forward_ad=True)": gradcheck(
                Cube.apply, (x.clone().requires_grad_(),), check_forward_ad=True
            ),
        }
    results["what the vmap staticmethod was told"] = seen["vmap info"]
    return results


@demo("Accumulating into the engine's gradient buffer")
def grad_buffers() -> dict[str, Any]:
    """`ctx.input_grad_buffers`: add a gradient in place instead of returning it.

    When a tensor is used in several places, the engine sums the gradients from
    each use in a buffer. A custom backward may write its contribution straight
    into that buffer and return None, which avoids allocating one more
    gradient-sized tensor. The buffer only exists if another use ran first, so
    the code must always keep the ordinary path too.
    """
    seen: list[str] = []

    class Double(Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2

        @staticmethod
        def backward(ctx, grad_output):
            (buffer,) = ctx.input_grad_buffers
            if buffer is None:
                seen.append("no buffer yet: returned a new tensor")
                return grad_output * 2
            seen.append(f"buffer held {buffer.tolist()}: added in place, returned None")
            # Valid only during this call: mutate it now, do not keep it.
            buffer.add_(grad_output, alpha=2)
            return None

    x = torch.tensor([1.0, 2.0], requires_grad=True)
    # Which use runs first in backward decides whether a buffer exists. Both
    # orders must give 5 + 2 = 7.
    ((x * 5).sum() + Double.apply(x).sum()).backward()
    first = x.grad.clone()
    x.grad = None
    (Double.apply(x).sum() + (x * 5).sum()).backward()
    return {
        "what backward saw": seen,
        "x.grad, other use built first": first,
        "x.grad, Double built first": x.grad,
        "reading the buffers outside backward": _error(
            lambda: Double.apply(x).grad_fn.input_grad_buffers
        ),
    }


@demo("The classes behind Function")
def function_classes() -> list[dict[str, Any]]:
    """How Function, FunctionCtx, BackwardCFunction and the legacy classes relate.

    For new code only `Function` matters. The others show up in tracebacks and
    in the docs, so it helps to know which are internal and which are leftovers.
    """

    class Square(Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x * x

        @staticmethod
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            return 2 * x * grad_output

    class DoubleInPlace(InplaceFunction):
        @staticmethod
        def forward(ctx, x):
            ctx.mark_dirty(x)
            return x.mul_(2)

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output * 2

    node = Square.apply(torch.ones(2, requires_grad=True)).grad_fn
    doubled = DoubleInPlace.apply(torch.ones(2, requires_grad=True).clone())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # The pre-0.4 calling convention: an instance with non-static methods.
        legacy = _error(lambda: NestedIOFunction()(torch.ones(1)))
    first_line = (NestedIOFunction.__doc__ or "").strip().splitlines()[0]
    return [
        {
            "class": "Function",
            "role": "base class for your own operations",
            "observed": f"type(Square) is FunctionMeta: {type(Square) is FunctionMeta}",
        },
        {
            "class": "FunctionMeta",
            "role": "metaclass: builds the node class for each Function",
            "observed": f"Square._backward_cls is {Square._backward_cls.__name__}",
        },
        {
            "class": "BackwardCFunction",
            "role": "internal: the graph node, and the ctx passed to forward and backward",
            "observed": f"isinstance(grad_fn, BackwardCFunction): {isinstance(node, BackwardCFunction)}",
        },
        {
            "class": "FunctionCtx",
            "role": "mixin with save_for_backward, mark_dirty, mark_non_differentiable, ...",
            "observed": f"issubclass(BackwardCFunction, FunctionCtx): {issubclass(BackwardCFunction, FunctionCtx)}",
        },
        {
            "class": "InplaceFunction",
            "role": "legacy: kept for backward compatibility, use Function",
            "observed": f"a subclass still works like a Function: {doubled.tolist()}",
        },
        {
            "class": "NestedIOFunction",
            "role": f"legacy: {first_line}",
            "observed": f"calling an instance: {legacy} ({len(caught)} deprecation warning)",
        },
    ]


# ---------------------------------------------------------------------------
# Gradient checking
# ---------------------------------------------------------------------------


@demo("gradcheck: a correct backward passes, a wrong one is caught")
def gradcheck_pass_and_fail(wrong_factor: float = 2.0, n: int = 3) -> dict[str, Any]:
    """Compare a hand-written backward with finite differences.

    gradcheck perturbs each input by ±eps, builds the numerical Jacobian from
    the change in the output, and compares it with the Jacobian assembled from
    backward. The function is y = x³ (elementwise); the wrong version returns
    `wrong_factor`·x² instead of 3x².
    """

    def cube(factor: float) -> type[Function]:
        class Cube(Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x**3

            @staticmethod
            def backward(ctx, grad_output):
                (x,) = ctx.saved_tensors
                return grad_output * factor * x**2

        return Cube

    right, wrong = cube(3.0), cube(wrong_factor)
    x = torch.linspace(0.5, 1.5, n, dtype=torch.float64, requires_grad=True)

    try:
        gradcheck(wrong.apply, (x,))
        message = "no error"
    except GradcheckError as err:
        # A subclass of RuntimeError whose text carries both Jacobians.
        message = f"GradcheckError: {err}"

    # The same two matrices, rebuilt here so that they can be drawn.
    eps = 1e-6
    base = x.detach()
    numerical = torch.stack(
        [
            (wrong.apply(base + eps * e) - wrong.apply(base - eps * e)) / (2 * eps)
            for e in torch.eye(n, dtype=torch.float64)
        ],
        dim=1,
    )
    analytical = torch.autograd.functional.jacobian(wrong.apply, base)
    return {
        "gradcheck(correct)": gradcheck(right.apply, (x,)),
        # fast_mode checks a random projection instead of every column: far
        # fewer function evaluations for functions with many inputs.
        "gradcheck(correct, fast_mode=True)": gradcheck(right.apply, (x,), fast_mode=True),
        "gradgradcheck(correct)": gradgradcheck(right.apply, (x,)),
        "gradcheck(wrong, raise_exception=False)": gradcheck(
            wrong.apply, (x,), raise_exception=False
        ),
        "gradcheck(wrong)": message,
        "GradcheckError is a RuntimeError": issubclass(GradcheckError, RuntimeError),
        "numerical": numerical,
        "analytical": analytical,
    }


@demo("Why gradcheck needs float64")
def gradcheck_precision(point: float = 1.5) -> dict[str, Any]:
    """The error of a central difference as a function of eps, in both precisions.

    A finite difference subtracts two nearly equal numbers. Shrinking eps
    reduces the truncation error (∝ eps²) but amplifies rounding error
    (∝ machine epsilon / eps). In float32 the two meet far above gradcheck's
    tolerance, so a correct backward fails the check.
    """
    exact = torch.exp(torch.tensor(point, dtype=torch.float64)).item()
    exponents = [k / 2 for k in range(-20, -1)]
    eps_values = [10.0**e for e in exponents]
    errors: dict[str, list[float]] = {}
    for dtype in (torch.float32, torch.float64):
        x = torch.tensor(point, dtype=dtype)
        row = []
        for eps in eps_values:
            estimate = (torch.exp(x + eps) - torch.exp(x - eps)) / (2 * eps)
            # The floor keeps an exactly right estimate drawable on a log axis.
            row.append(max(abs(estimate.item() - exact) / exact, 1e-17))
        errors[str(dtype).removeprefix("torch.")] = row

    class Exp(Function):
        @staticmethod
        def forward(ctx, x):
            y = x.exp()
            ctx.save_for_backward(y)
            return y

        @staticmethod
        def backward(ctx, grad_output):
            (y,) = ctx.saved_tensors
            return grad_output * y

    x32 = torch.tensor([point], dtype=torch.float32, requires_grad=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        single = gradcheck(Exp.apply, (x32,), raise_exception=False)
    return {
        "eps": eps_values,
        "relative error": errors,
        # gradcheck accepts |numerical - analytical| <= atol + rtol * |numerical|.
        "gradcheck defaults": {"eps": 1e-6, "atol": 1e-5, "rtol": 1e-3},
        "gradcheck(correct Exp, float32 input)": single,
        "its warning": str(caught[0].message).strip() if caught else "none",
        "gradcheck(correct Exp, float64 input)": gradcheck(
            Exp.apply, (x32.detach().double().requires_grad_(),)
        ),
    }
