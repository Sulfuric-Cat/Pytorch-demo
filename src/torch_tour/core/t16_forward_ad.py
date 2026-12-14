"""core/16 · Forward-mode AD and the functional API.

Reverse mode (backward) gives the gradient of one output with respect to all
inputs in one pass. Forward mode gives the derivative of all outputs along one
input direction in one pass, without storing a graph. Which one is cheaper
depends on the shape of the function, and combining the two is the efficient way
to get Hessian-vector products. `torch.autograd.functional` wraps both into
jacobian/hessian helpers; the docs point new code to `torch.func` (core/17).

Docs: https://docs.pytorch.org/docs/stable/autograd.html#forward-mode-automatic-differentiation
      https://docs.pytorch.org/docs/stable/autograd.html#functional-higher-level-api
      https://docs.pytorch.org/tutorials/intermediate/forward_ad_usage.html
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from typing import Any

import torch
import torch.autograd.forward_ad as fwAD
from torch.autograd import functional as AF

from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/16",
    title="Forward-mode AD and the functional API",
    summary=(
        "Dual tensors and Jacobian-vector products in one forward pass, when forward "
        "mode beats reverse mode, forward-over-reverse Hessian-vector products, and "
        "the jacobian/hessian/vjp/jvp/hvp/vhp helpers of torch.autograd.functional."
    ),
    apis=(
        Api("torch.autograd.forward_ad.dual_level", stability="beta"),
        Api("torch.autograd.forward_ad.make_dual", stability="beta"),
        Api("torch.autograd.forward_ad.unpack_dual", stability="beta"),
        Api("torch.autograd.forward_ad.enter_dual_level", stability="beta"),
        Api("torch.autograd.forward_ad.exit_dual_level", stability="beta"),
        Api("torch.autograd.forward_ad.UnpackedDualTensor", stability="beta"),
        Api("torch.autograd.forward_ad.UnpackedDualTensor.primal", stability="beta"),
        Api("torch.autograd.forward_ad.UnpackedDualTensor.tangent", stability="beta"),
        Api("torch.autograd.functional.jacobian"),
        Api("torch.autograd.functional.hessian"),
        Api("torch.autograd.functional.vjp"),
        Api("torch.autograd.functional.jvp"),
        Api("torch.autograd.functional.hvp"),
        Api("torch.autograd.functional.vhp"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/stable/autograd.html",
        "https://docs.pytorch.org/tutorials/intermediate/forward_ad_usage.html",
        "https://docs.pytorch.org/docs/stable/func.html",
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

    The first dual tensor of a process triggers a lazy import that goes through
    a deprecated internal path and prints a FutureWarning about torch.jit.script.
    It has nothing to do with the code in these demos, so it is absorbed here.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with fwAD.dual_level():
            fwAD.make_dual(torch.zeros(1), torch.zeros(1))


def _wave(x: torch.Tensor) -> torch.Tensor:
    """R³ -> R², the small example function of this topic."""
    return torch.stack([x[0] * x[1], x[1].sin() * x[2]])


def _coupled(x: torch.Tensor) -> torch.Tensor:
    """R^n -> R with a Hessian that has a diagonal and neighbour terms."""
    return (x**3).sum() + (x[:-1] * x[1:]).sum()


# ---------------------------------------------------------------------------
# Dual tensors
# ---------------------------------------------------------------------------


@demo("Dual tensors: a value and a direction travelling together")
def dual_numbers(direction: int = 0) -> dict[str, Any]:
    """Compute a Jacobian-vector product with `torch.autograd.forward_ad`.

    A dual tensor carries a primal (the value) and a tangent (how the value
    changes along a chosen input direction). Every operation updates both, so
    the tangent of the output is J·v: one forward pass, no graph, no backward.
    The function is f(x) = [x0·x1, sin(x1)·x2].
    """
    _load_forward_ad()
    x = torch.tensor([1.0, 2.0, 3.0])
    v = torch.zeros(3)
    # A one-hot direction picks one column of the Jacobian.
    v[direction] = 1.0

    # Tangents only exist inside a level; leaving it clears them, so a tangent
    # can never leak into a later, unrelated computation.
    with fwAD.dual_level():
        dual = fwAD.make_dual(x, v)
        out = _wave(dual)
        unpacked = fwAD.unpack_dual(out)
        inside = {
            "repr of the dual input": repr(dual),
            "type(unpack_dual(out))": type(unpacked).__name__,
            "primal = f(x)": unpacked.primal,
            "tangent = J·v": unpacked.tangent,
            # UnpackedDualTensor is a namedtuple, so it also unpacks
            # positionally: primal, tangent = fwAD.unpack_dual(out)
            "isinstance(unpacked, UnpackedDualTensor)": isinstance(
                unpacked, fwAD.UnpackedDualTensor
            ),
            "it is a (primal, tangent) tuple": isinstance(unpacked, tuple) and len(unpacked) == 2,
            "unpack_dual of a plain tensor: tangent": fwAD.unpack_dual(x).tangent,
            # The primal of the dual is a view of x, not a copy.
            "dual shares memory with x": fwAD.unpack_dual(dual).primal.data_ptr() == x.data_ptr(),
            "a second dual_level() inside the first": _error(lambda: fwAD.dual_level().__enter__()),
            "tangent of the wrong shape": _error(lambda: fwAD.make_dual(x, torch.ones(2))),
            "integer primal": _error(
                lambda: fwAD.make_dual(torch.tensor([1, 2]), torch.tensor([1, 2]))
            ),
        }
    after = fwAD.unpack_dual(out).tangent

    # The context manager is a pair of functions underneath. Use them only when
    # a `with` block is impossible, and always exit in a finally.
    level = fwAD.enter_dual_level()
    try:
        by_hand = fwAD.unpack_dual(_wave(fwAD.make_dual(x, v))).tangent
    finally:
        fwAD.exit_dual_level(level=level)

    jacobian = AF.jacobian(_wave, x)
    return {
        **inside,
        "tangent of `out` after the level closed": after,
        "enter_dual_level() returned level": level,
        "tangent via enter/exit_dual_level": by_hand,
        "column of the reverse-mode Jacobian": jacobian[:, direction],
        "make_dual outside any level": _error(lambda: fwAD.make_dual(x, v)),
    }


@demo("A JVP in one forward pass, checked three ways")
def jvp_one_pass(width: int = 6, seed: int = 0) -> dict[str, Any]:
    """Directional derivative of a small network along a random direction.

    Forward mode is compared with a central finite difference (the definition)
    and with J·v assembled from the full reverse-mode Jacobian (`width` backward
    passes for the same information).
    """
    _load_forward_ad()
    g = torch.Generator().manual_seed(seed)
    w1 = torch.randn(16, 4, generator=g, dtype=torch.float64)
    w2 = torch.randn(width, 16, generator=g, dtype=torch.float64) / 4
    x = torch.randn(4, generator=g, dtype=torch.float64)
    v = torch.randn(4, generator=g, dtype=torch.float64)

    def net(inp: torch.Tensor) -> torch.Tensor:
        return w2 @ torch.tanh(w1 @ inp)

    with fwAD.dual_level():
        forward = fwAD.unpack_dual(net(fwAD.make_dual(x, v))).tangent
    # float64 on purpose: in float32 the finite difference would be the
    # least accurate of the three (see core/15, "Why gradcheck needs float64").
    h = 1e-6
    finite = (net(x + h * v) - net(x - h * v)) / (2 * h)
    reverse = AF.jacobian(net, x) @ v
    return {
        "forward mode (1 pass)": forward,
        "finite difference (2 evaluations, approximate)": finite,
        f"reverse-mode Jacobian @ v ({width} backward passes)": reverse,
        "max |forward - reverse|": float((forward - reverse).abs().max()),
        "max |forward - finite difference|": float((forward - finite).abs().max()),
    }


@demo("Forward or reverse? Count the passes for a full Jacobian")
def mode_cost(inputs: int = 6, outputs: int = 3) -> dict[str, Any]:
    """Build the Jacobian of f: R^inputs -> R^outputs both ways and count passes.

    Forward mode yields one column per pass (one per input), reverse mode one
    row per pass (one per output). A loss has one output, which is why training
    uses reverse mode; a function with few inputs and many outputs is the
    opposite case.
    """
    _load_forward_ad()

    def measure(n_in: int, n_out: int) -> dict[str, Any]:
        g = torch.Generator().manual_seed(n_in * 100 + n_out)
        w = torch.randn(n_out, n_in, generator=g)
        x = torch.randn(n_in, generator=g)

        def f(inp: torch.Tensor) -> torch.Tensor:
            return torch.tanh(w @ inp)

        columns = []
        with fwAD.dual_level():
            for basis in torch.eye(n_in):
                # One dual forward pass per input direction.
                columns.append(fwAD.unpack_dual(f(fwAD.make_dual(x, basis))).tangent)
        by_forward = torch.stack(columns, dim=1)

        leaf = x.clone().requires_grad_()
        y = f(leaf)
        rows = []
        for basis in torch.eye(n_out):
            # One backward pass per output; the graph is kept for the next one.
            rows.append(torch.autograd.grad(y, leaf, grad_outputs=basis, retain_graph=True)[0])
        by_reverse = torch.stack(rows)
        return {
            "inputs": n_in,
            "outputs": n_out,
            "forward passes": len(columns),
            "reverse passes": len(rows),
            "same Jacobian": bool(torch.allclose(by_forward, by_reverse, atol=1e-6)),
            "jacobian": by_forward,
        }

    chosen = measure(inputs, outputs)
    sweep = [measure(n_in, n_out) for n_in, n_out in ((1, 32), (4, 16), (8, 8), (16, 4), (32, 1))]
    for row in sweep:
        del row["jacobian"]
    return {
        "jacobian": chosen.pop("jacobian"),
        "chosen": chosen,
        "cheaper mode": (
            "forward" if inputs < outputs else "reverse" if outputs < inputs else "either"
        ),
        "sweep": sweep,
    }


@demo("Hessian-vector products: forward over reverse")
def hessian_vector_product(n: int = 5, seed: int = 0) -> dict[str, Any]:
    """H·v without ever building H, by pushing a tangent through a gradient.

    The gradient is itself a function R^n -> R^n, and H·v is its directional
    derivative. Reverse mode computes the gradient; running that computation on
    dual tensors gives the derivative of the gradient along v in the same pass.
    """
    _load_forward_ad()
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, generator=g, dtype=torch.float64)
    v = torch.randn(n, generator=g, dtype=torch.float64)

    with fwAD.dual_level():
        dual = fwAD.make_dual(x.clone().requires_grad_(), v)
        (grad,) = torch.autograd.grad(_coupled(dual), dual)
        # The backward pass ran on dual tensors, so the gradient has a tangent.
        forward_over_reverse = fwAD.unpack_dual(grad).tangent

    # The classic alternative: differentiate (gradient · v) a second time.
    # It has to keep the graph of the first backward pass in memory.
    leaf = x.clone().requires_grad_()
    (grad,) = torch.autograd.grad(_coupled(leaf), leaf, create_graph=True)
    (reverse_over_reverse,) = torch.autograd.grad(grad @ v, leaf)

    hessian = AF.hessian(_coupled, x)
    return {
        "forward over reverse": forward_over_reverse,
        "reverse over reverse (double backward)": reverse_over_reverse,
        "full Hessian @ v (n times the work)": hessian @ v,
        "max difference between the three": float(
            max(
                (forward_over_reverse - hessian @ v).abs().max(),
                (reverse_over_reverse - hessian @ v).abs().max(),
            )
        ),
        "hessian": hessian,
    }


# ---------------------------------------------------------------------------
# torch.autograd.functional
# ---------------------------------------------------------------------------


@demo("autograd.functional.jacobian and its strategies")
def functional_jacobian(vectorize: bool = False, strategy: str = "reverse-mode") -> dict[str, Any]:
    """The Jacobian of f(x) = [x0·x1, sin(x1)·x2] and what the options change.

    By default `jacobian` loops over outputs in Python, one backward pass each.
    `vectorize=True` batches those passes with vmap, and only then may
    `strategy="forward-mode"` be chosen, which batches over inputs instead.
    """
    _load_forward_ad()
    x = torch.tensor([1.0, 2.0, 3.0])
    try:
        jacobian = AF.jacobian(_wave, x, vectorize=vectorize, strategy=strategy)
        note = "ok"
    except NotImplementedError as err:
        # Forward mode is only implemented on the vectorized path.
        jacobian = AF.jacobian(_wave, x)
        note = f"NotImplementedError: {err}"

    def constant(_x: torch.Tensor) -> torch.Tensor:
        return torch.ones(2)

    def two_args(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a * b.sum()

    blocks = AF.jacobian(two_args, (x, torch.ones(2)))
    graph = AF.jacobian(_wave, x, create_graph=True)
    return {
        "jacobian": jacobian,
        f"vectorize={vectorize}, strategy={strategy!r}": note,
        "analytic": torch.tensor([[x[1], x[0], 0.0], [0.0, x[1].cos() * x[2], x[1].sin()]]),
        # An output that does not depend on the input: zeros by default,
        # an error when strict=True (useful to catch a detached graph).
        "constant function": AF.jacobian(constant, x).tolist(),
        "constant function, strict=True": _error(lambda: AF.jacobian(constant, x, strict=True)),
        # Several inputs give one block per input.
        "two inputs (3,) and (2,): block shapes": [tuple(b.shape) for b in blocks],
        # create_graph=True makes the Jacobian itself differentiable.
        "create_graph=True: result has a grad_fn": graph.grad_fn is not None,
    }


@demo("autograd.functional.hessian")
def functional_hessian(n: int = 5, forward_over_reverse: bool = False) -> dict[str, Any]:
    """The Hessian of f(x) = Σ x_i³ + Σ x_i·x_(i+1): 6x on the diagonal, 1 beside it.

    `hessian` is the Jacobian of the gradient. `outer_jacobian_strategy` picks
    how that outer Jacobian is taken; forward mode over the reverse-mode
    gradient is usually the cheaper combination.
    """
    _load_forward_ad()
    x = torch.linspace(-1.0, 1.0, n)
    if forward_over_reverse:
        # As with jacobian, forward mode exists only on the vectorized path:
        # one batched forward pass over the gradient instead of n backward passes.
        hessian = AF.hessian(_coupled, x, vectorize=True, outer_jacobian_strategy="forward-mode")
    else:
        # The default differentiates the gradient with one more backward pass
        # per input, which needs the graph of the first pass kept in memory.
        hessian = AF.hessian(_coupled, x)
    expected = (
        torch.diag(6 * x) + torch.diag(torch.ones(n - 1), 1) + torch.diag(torch.ones(n - 1), -1)
    )
    return {
        "hessian": hessian.detach(),
        "matches 6·diag(x) + neighbours": bool(torch.allclose(hessian, expected, atol=1e-6)),
        "symmetric": bool(torch.allclose(hessian, hessian.T)),
        "strategy": "forward over reverse" if forward_over_reverse else "reverse over reverse",
    }


@demo("vjp, jvp, hvp, vhp: products without the matrix")
def functional_products() -> list[dict[str, Any]]:
    """The four product helpers against the explicit Jacobian and Hessian.

    Each returns `(f(x), product)`. They exist because the product costs about
    one extra pass, while the matrix costs one pass per row or column.
    """
    x = torch.tensor([1.0, 2.0, 3.0])
    v_in = torch.tensor([1.0, -1.0, 0.5])
    v_out = torch.tensor([2.0, -1.0])
    jacobian = AF.jacobian(_wave, x)
    hessian = AF.hessian(_coupled, x)

    def row(name: str, result: torch.Tensor, expected: torch.Tensor, how: str) -> dict[str, Any]:
        return {
            "call": name,
            "result": str([round(float(r), 4) for r in result]),
            "equals": how,
            "matches": bool(torch.allclose(result, expected, atol=1e-5)),
        }

    return [
        # One backward pass.
        row("vjp(f, x, v)", AF.vjp(_wave, x, v_out)[1], v_out @ jacobian, "vᵀ·J"),
        # Not forward mode: this helper uses two backward passes (the "double
        # backward trick"); its docs recommend torch.func.jvp or forward_ad.
        row("jvp(f, x, v)", AF.jvp(_wave, x, v_in)[1], jacobian @ v_in, "J·v"),
        # vhp is one double backward. hvp needs the double backward trick on
        # top of that and its docs call it "significantly slower than vhp": for
        # a symmetric Hessian the two are equal, so prefer vhp.
        row("hvp(g, x, v)", AF.hvp(_coupled, x, v_in)[1], hessian @ v_in, "H·v"),
        row("vhp(g, x, v)", AF.vhp(_coupled, x, v_in)[1], v_in @ hessian, "vᵀ·H"),
    ]


@demo("The same Jacobian from autograd.functional and from torch.func")
def both_apis(n: int = 16) -> dict[str, Any]:
    """`torch.autograd.functional` next to its successor, `torch.func`.

    The docstrings of `functional.jacobian` and `functional.hessian` say: please
    consider `torch.func.jacrev`, `jacfwd` and `hessian` instead. Those compose
    with vmap and are vectorized throughout. The results are the same; the
    timings are printed for curiosity only and vary from run to run.
    """
    _load_forward_ad()
    g = torch.Generator().manual_seed(0)
    w = torch.randn(n, n, generator=g) / n**0.5
    x = torch.randn(n, generator=g)

    def f(inp: torch.Tensor) -> torch.Tensor:
        return torch.tanh(w @ inp)

    def scalar(inp: torch.Tensor) -> torch.Tensor:
        return f(inp).pow(2).sum()

    def timed(fn: Callable[[], torch.Tensor]) -> tuple[torch.Tensor, float]:
        # A single call each: enough to show the order of magnitude, far too
        # little to rank the methods on a shared machine.
        start = time.perf_counter()
        result = fn()
        return result, (time.perf_counter() - start) * 1e3

    # jacrev batches backward passes over outputs, jacfwd batches forward
    # passes over inputs; for a square Jacobian like this one either will do.
    calls = {
        "autograd.functional.jacobian (Python loop)": lambda: AF.jacobian(f, x),
        "autograd.functional.jacobian(vectorize=True)": lambda: AF.jacobian(f, x, vectorize=True),
        "torch.func.jacrev": lambda: torch.func.jacrev(f)(x),
        "torch.func.jacfwd": lambda: torch.func.jacfwd(f)(x),
    }
    results = {name: timed(fn) for name, fn in calls.items()}
    reference = results["autograd.functional.jacobian (Python loop)"][0]
    hess_old, hess_old_ms = timed(lambda: AF.hessian(scalar, x))
    hess_new, hess_new_ms = timed(lambda: torch.func.hessian(scalar)(x))
    return {
        "jacobian": reference,
        "all four Jacobians agree": all(
            torch.allclose(result, reference, atol=1e-5) for result, _ in results.values()
        ),
        "the two Hessians agree": bool(torch.allclose(hess_old, hess_new, atol=1e-4)),
        "milliseconds (noisy, do not compare closely)": {
            **{name: round(ms, 2) for name, (_, ms) in results.items()},
            "autograd.functional.hessian": round(hess_old_ms, 2),
            "torch.func.hessian": round(hess_new_ms, 2),
        },
    }
