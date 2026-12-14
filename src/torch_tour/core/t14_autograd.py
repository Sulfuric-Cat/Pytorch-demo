"""core/14 · Autograd mechanics and the graph.

Every training step relies on autograd recording a graph of operations and
walking it backwards. Knowing what is recorded, what is kept alive, and when the
engine refuses to continue turns its error messages from riddles into pointers.
This topic opens the graph up: nodes, saved tensors, hooks, version counters,
grad modes and the debugging tools.

Docs: https://docs.pytorch.org/docs/stable/autograd.html
      https://docs.pytorch.org/docs/stable/notes/autograd.html
      https://docs.pytorch.org/docs/stable/torch.html#locally-disabling-gradient-computation
"""

from __future__ import annotations

import threading
import warnings
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.autograd import graph as autograd_graph

from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/14",
    title="Autograd mechanics and the graph",
    summary=(
        "What autograd records, how backward and grad walk it, which tensors keep "
        "gradients, how grad modes, hooks and in-place checks behave, and how to "
        "debug a graph that produces NaN."
    ),
    apis=(
        Api("torch.autograd.backward"),
        Api("torch.autograd.grad"),
        Api("torch.Tensor.backward"),
        Api("torch.Tensor.grad"),
        Api("torch.Tensor.requires_grad"),
        Api("torch.Tensor.requires_grad_"),
        Api("torch.Tensor.is_leaf"),
        Api("torch.Tensor.retain_grad"),
        Api("torch.Tensor.retains_grad"),
        Api("torch.Tensor.detach"),
        Api("torch.Tensor.detach_"),
        Api("torch.Tensor.register_hook"),
        Api("torch.Tensor.register_post_accumulate_grad_hook"),
        Api("torch.Tensor.is_inference"),
        Api("torch.no_grad"),
        Api("torch.enable_grad"),
        Api("torch.autograd.grad_mode.set_grad_enabled"),
        Api("torch.autograd.grad_mode.inference_mode"),
        Api("torch.is_grad_enabled"),
        Api("torch.is_inference_mode_enabled"),
        Api("torch.autograd.grad_mode.enforce_grad_layout_policy"),
        Api("torch.nn.Module.zero_grad"),
        Api("torch.optim.Optimizer.zero_grad"),
        Api("torch.autograd.detect_anomaly"),
        Api("torch.autograd.set_detect_anomaly"),
        Api("torch.is_anomaly_enabled"),
        Api("torch.is_anomaly_check_nan_enabled"),
        Api("torch.autograd.grad_mode.set_multithreading_enabled"),
        Api("torch.autograd.graph.Node"),
        Api("torch.autograd.graph.Node.name"),
        Api("torch.autograd.graph.Node.next_functions"),
        Api("torch.autograd.graph.Node.metadata"),
        Api("torch.autograd.graph.Node.register_hook"),
        Api("torch.autograd.graph.Node.register_prehook"),
        Api("torch.autograd.graph.GradientEdge"),
        Api("torch.autograd.graph.get_gradient_edge"),
        Api("torch.autograd.graph.increment_version"),
        Api("torch.autograd.graph.saved_tensors_hooks"),
        Api("torch.autograd.graph.save_on_cpu"),
        Api("torch.autograd.graph.disable_saved_tensors_hooks"),
        Api("torch.autograd.graph.register_multi_grad_hook"),
        Api("torch.autograd.graph.allow_mutation_on_saved_tensors"),
        Api("torch.autograd.graph.node_creation_hook"),
        Api("torch.autograd.graph.queue_callback"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/stable/autograd.html",
        "https://docs.pytorch.org/docs/stable/notes/autograd.html",
        "https://docs.pytorch.org/docs/stable/generated/torch.autograd.backward.html",
        "https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html",
    ),
)


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def _shape(t: torch.Tensor) -> str:
    return "x".join(map(str, t.shape)) or "scalar"


# ---------------------------------------------------------------------------
# backward and grad
# ---------------------------------------------------------------------------


@demo("backward and grad: the two ways into the engine")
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


@demo("Options of grad: retain_graph, allow_unused, grad_outputs, is_grads_batched")
def grad_options(n: int = 4) -> dict[str, Any]:
    """The keyword arguments of `torch.autograd.grad`, each with the error it prevents.

    The function is y_i = x_i · x_(i-1) (indices wrap), so its Jacobian has two
    non-zero bands and is easy to recognise in the heatmap.
    """
    x = torch.arange(1.0, n + 1, requires_grad=True)
    unused = torch.tensor(1.0, requires_grad=True)

    def f() -> torch.Tensor:
        return x * x.roll(1)

    errors = {}
    y = f().sum()
    torch.autograd.grad(y, x)
    # The first pass freed the saved tensors to release memory early.
    errors["second grad() on the same graph"] = _error(lambda: torch.autograd.grad(y, x))
    y = f().sum()
    torch.autograd.grad(y, x, retain_graph=True)
    second = torch.autograd.grad(y, x)[0]

    errors["input that the output does not depend on"] = _error(
        lambda: torch.autograd.grad(f().sum(), [x, unused])
    )
    # A vector output has no single gradient: autograd computes vᵀ·J and needs v.
    errors["non-scalar output without grad_outputs"] = _error(lambda: torch.autograd.grad(f(), x))

    v = torch.zeros(n)
    v[0] = 1.0
    # One backward pass gives one row combination vᵀ·J. With a one-hot v: row 0.
    row0 = torch.autograd.grad(f(), x, grad_outputs=v)[0]
    # is_grads_batched runs the backward pass under vmap: every row of the
    # identity is one v, so the whole Jacobian comes out of a single call.
    jacobian = torch.autograd.grad(f(), x, grad_outputs=torch.eye(n), is_grads_batched=True)[0]
    return {
        "errors": errors,
        "after retain_graph=True the second call works": second,
        "allow_unused=True": torch.autograd.grad(f().sum(), [x, unused], allow_unused=True)[1],
        # materialize_grads turns that None into zeros, which saves an `if` later.
        "allow_unused=True, materialize_grads=True": torch.autograd.grad(
            f().sum(), [x, unused], allow_unused=True, materialize_grads=True
        )[1],
        "grad_outputs = one-hot(0) gives Jacobian row 0": row0,
        "jacobian": jacobian,
    }


# ---------------------------------------------------------------------------
# The graph itself
# ---------------------------------------------------------------------------

EXPRESSIONS = ("mse of a linear layer", "shared subexpression", "branch with detach")


def _build_expression(name: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(0)
    if name == "mse of a linear layer":
        w = torch.randn(3, 2, generator=g, requires_grad=True)
        b = torch.zeros(3, requires_grad=True)
        x = torch.randn(4, 2, generator=g)
        target = torch.randn(4, 3, generator=g)
        return ((x @ w.T + b - target) ** 2).mean(), {"w": w, "b": b}
    if name == "shared subexpression":
        a = torch.randn(3, generator=g, requires_grad=True)
        h = a.exp()
        # h feeds two operations: its node gets two outgoing edges, and backward
        # sums the two gradients that arrive there.
        return (h * h.sin()).sum(), {"a": a}
    if name == "branch with detach":
        a = torch.randn(3, generator=g, requires_grad=True)
        b = torch.randn(3, generator=g, requires_grad=True)
        # The detached branch is a constant to autograd: no edge leads into it.
        return (a * b + (a * 2).detach() * b).sum(), {"a": a, "b": b}
    raise ValueError(f"unknown expression {name!r}; choose one of {EXPRESSIONS}")


@demo("The graph autograd records")
def graph_walk(expression: str = "mse of a linear layer") -> dict[str, Any]:
    """Walk the graph behind a loss with the `torch.autograd.graph.Node` API.

    A tensor's `grad_fn` is the node that produced it. Each node knows the nodes
    of its inputs (`next_functions`) and holds the tensors its derivative
    formula needs (`_saved_*`). Those saved tensors are the memory cost of
    training, which is why they are listed per node here.
    """
    loss, leaves = _build_expression(expression)
    leaf_names = {id(t): name for name, t in leaves.items()}
    ids: dict[autograd_graph.Node, int] = {}
    nodes: list[dict[str, Any]] = []
    edges: list[tuple[int, int]] = []

    def visit(fn: autograd_graph.Node) -> int:
        if fn in ids:
            return ids[fn]
        ids[fn] = len(ids)
        row: dict[str, Any] = {"id": ids[fn], "name": fn.name(), "leaf": "", "saved": {}}
        if hasattr(fn, "variable"):
            # AccumulateGrad is the node of a leaf: it adds what arrives to .grad.
            var = fn.variable
            row["leaf"] = f"{leaf_names.get(id(var), 'leaf')} ({_shape(var)})"
        for attr in dir(fn):
            # _raw_saved_* are the same tensors still in packed form; skip them.
            if attr.startswith("_saved_"):
                value = getattr(fn, attr)
                if isinstance(value, torch.Tensor):
                    row["saved"][attr[7:]] = f"tensor {_shape(value)}"
        nodes.append(row)
        # An entry is (None, 0) for an input that needs no gradient (a constant).
        for parent, _input_nr in fn.next_functions:
            if parent is not None:
                edges.append((visit(parent), ids[fn]))
        return ids[fn]

    visit(loss.grad_fn)
    saved = [s for row in nodes for s in row["saved"].values()]
    return {
        "nodes": nodes,
        "edges": edges,
        "root": f"{loss.grad_fn.name()} (is a Node: {isinstance(loss.grad_fn, autograd_graph.Node)})",
        "node count": len(nodes),
        "saved tensors": len(saved),
    }


@demo("Leaf and non-leaf tensors")
def leaf_and_nonleaf() -> dict[str, Any]:
    """Which tensors are leaves, which get a `.grad`, and how to change that.

    A leaf is a tensor that was not produced by a recorded operation. Only
    leaves that require grad keep their gradient after backward, because
    intermediate gradients are normally garbage the moment they are used.
    """
    data = torch.tensor([1.0, 2.0, 3.0])
    w = torch.tensor([0.5, -1.0, 2.0], requires_grad=True)
    hidden = w * data
    kept = hidden * 2
    # Ask for the gradient of an intermediate result before backward runs.
    kept.retain_grad()
    cut = kept.detach()
    loss = (kept**2).sum() + cut.sum()
    loss.backward()

    def describe(name: str, t: torch.Tensor) -> dict[str, Any]:
        with warnings.catch_warnings():
            # Reading .grad of a non-leaf warns; the None it returns is the point here.
            warnings.simplefilter("ignore")
            grad = t.grad
        return {
            "tensor": name,
            "requires_grad": t.requires_grad,
            "is_leaf": t.is_leaf,
            "grad_fn": t.grad_fn.name() if t.grad_fn is not None else None,
            "retains_grad": t.retains_grad,
            ".grad after backward": None if grad is None else str(grad.tolist()),
        }

    rows = [
        describe("data (plain tensor)", data),
        describe("w (requires_grad=True)", w),
        describe("hidden = w * data", hidden),
        describe("kept = hidden * 2, retain_grad()", kept),
        describe("cut = kept.detach()", cut),
        describe("loss", loss),
    ]

    # detach() returns a tensor that shares memory with the original.
    shares = cut.data_ptr() == kept.data_ptr()
    # detach_() cuts a tensor out of the graph in place: it becomes a leaf.
    branch = w * 2
    before = (branch.is_leaf, branch.requires_grad)
    branch.detach_()
    # requires_grad_() switches a leaf on or off in place, e.g. to freeze a layer.
    frozen = torch.ones(2, requires_grad=True).requires_grad_(False)
    return {
        "rows": rows,
        "facts": {
            "detach() shares memory with the original": shares,
            "(is_leaf, requires_grad) of w * 2": before,
            "... after detach_()": (branch.is_leaf, branch.requires_grad),
            "ones(2, requires_grad=True).requires_grad_(False).requires_grad": (
                frozen.requires_grad
            ),
        },
        "errors": {
            "integer tensor .requires_grad_()": _error(
                lambda: torch.tensor([1, 2]).requires_grad_()
            ),
            "(w * 2).requires_grad_(False)": _error(lambda: (w * 2).requires_grad_(False)),
        },
    }


@demo("Gradients accumulate until they are cleared")
def accumulation_and_zeroing(repeats: int = 3, set_to_none: bool = True) -> dict[str, Any]:
    """Call backward several times, then clear with `zero_grad(set_to_none=...)`.

    backward adds to `.grad` instead of replacing it. That is what makes
    gradient accumulation over several small batches work, and it is also the
    classic bug when the `zero_grad` call is forgotten.
    """
    model = nn.Linear(2, 1)
    x = torch.ones(1, 2)
    history = []
    for _ in range(repeats):
        model(x).sum().backward()
        history.append(model.weight.grad.flatten().tolist())
    grad_object = model.weight.grad
    model(x).sum().backward()
    # From the second pass on the engine adds in place: same tensor object.
    in_place = model.weight.grad is grad_object

    model.zero_grad(set_to_none=set_to_none)
    after_module = model.weight.grad
    # set_to_none=True (the default) drops the tensor instead of filling it with
    # zeros: no memset, and an optimizer skips a parameter whose grad is None,
    # while a zero gradient still triggers weight decay and momentum updates.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.1)
    before = model.weight.detach().clone()
    optimizer.step()
    moved = not torch.equal(before, model.weight)

    model(x).sum().backward()
    optimizer.zero_grad(set_to_none=set_to_none)
    return {
        "weight.grad after each backward": history,
        "later passes add into the same grad tensor": in_place,
        f"model.zero_grad(set_to_none={set_to_none}) leaves weight.grad": (
            None if after_module is None else after_module.flatten().tolist()
        ),
        "optimizer.step() right after that still moves the weights": moved,
        f"optimizer.zero_grad(set_to_none={set_to_none}) leaves weight.grad": (
            None if model.weight.grad is None else model.weight.grad.flatten().tolist()
        ),
    }


@demo("Default gradient layouts")
def gradient_layout() -> dict[str, Any]:
    """The memory layout of `.grad` follows the parameter, unless told otherwise.

    Optimizers run `param -= lr * grad` elementwise, which is fastest when both
    tensors walk memory in the same order. The engine therefore gives the first
    gradient of a leaf the strides of the leaf, copying if it has to.
    """
    g = torch.Generator().manual_seed(0)
    # A permuted leaf: its strides are not the row-major ones for its shape.
    p = torch.randn(2, 3, 4, generator=g).permute(2, 0, 1).requires_grad_()
    other = torch.randn(4, 2, 3, generator=g)

    (p * other).sum().backward()
    enforced = p.grad.stride()
    p.grad = None
    # The gradient arriving at p is a freshly computed tensor with ordinary
    # row-major strides. With enforcement off the engine may keep it as it is
    # instead of copying it into p's layout.
    with torch.autograd.grad_mode.enforce_grad_layout_policy(False):
        (p * other).sum().backward()
    relaxed = p.grad.stride()
    return {
        "p.shape": tuple(p.shape),
        "p.stride()": p.stride(),
        "p.is_contiguous()": p.is_contiguous(),
        "p.grad.stride() by default": enforced,
        "p.grad.stride() under enforce_grad_layout_policy(False)": relaxed,
        "the values are the same either way": bool(torch.equal(p.grad, other)),
    }


@demo("Higher-order gradients")
def higher_order(order: int = 3, points: int = 81, span: float = 3.0) -> dict[str, Any]:
    """Differentiate tanh repeatedly by differentiating the gradient's own graph.

    `create_graph=True` records the backward pass itself, so its result can be
    differentiated again. Without it the gradient is a plain tensor with no
    history.
    """
    x = torch.linspace(-span, span, points, dtype=torch.float64, requires_grad=True)
    y = torch.tanh(x)
    curves = {"tanh(x)": y.detach().tolist()}
    current = y
    for k in range(1, order + 1):
        # Each y_i depends only on x_i, so the gradient of the sum is the
        # elementwise derivative. The last pass does not need a graph.
        (current,) = torch.autograd.grad(current.sum(), x, create_graph=k < order)
        curves[f"derivative {k}"] = current.detach().tolist()

    t = torch.tanh(x.detach())
    plain = torch.autograd.grad(torch.tanh(x).sum(), x)[0]
    return {
        "x": x.detach().tolist(),
        "curves": curves,
        "max error of derivative 1 against 1 - tanh²": float(
            (torch.tensor(curves["derivative 1"]) - (1 - t**2)).abs().max()
        ),
        "last gradient has a grad_fn": current.grad_fn is not None,
        "gradient without create_graph requires grad": plain.requires_grad,
    }


# ---------------------------------------------------------------------------
# Grad modes
# ---------------------------------------------------------------------------


@demo("Grad modes compared")
def grad_modes() -> list[dict[str, Any]]:
    """Run `x * 2` under every way of switching recording off or on.

    no_grad skips recording; inference_mode additionally marks what it creates
    as inference tensors that can never enter a graph, which lets torch skip
    version counting and view tracking.
    """
    x = torch.ones(2, requires_grad=True)
    rows = []

    def probe(label: str) -> None:
        y = x * 2
        rows.append(
            {
                "mode": label,
                "is_grad_enabled()": torch.is_grad_enabled(),
                "is_inference_mode_enabled()": torch.is_inference_mode_enabled(),
                "result.requires_grad": y.requires_grad,
                "result.is_inference()": y.is_inference(),
            }
        )

    probe("default")
    with torch.no_grad():
        probe("no_grad()")
        with torch.enable_grad():
            probe("no_grad() > enable_grad()")
    # set_grad_enabled takes the decision as a value, e.g. `training` or `not frozen`.
    with torch.autograd.grad_mode.set_grad_enabled(False):
        probe("set_grad_enabled(False)")
    with torch.inference_mode():
        probe("inference_mode()")
        # Grad mode and inference mode are separate switches: enable_grad cannot
        # undo inference mode, only inference_mode(False) can.
        with torch.enable_grad():
            probe("inference_mode() > enable_grad()")
        with torch.inference_mode(False):
            probe("inference_mode() > inference_mode(False)")

    # All of them also work as decorators, which covers a whole function.
    @torch.no_grad()
    def evaluate() -> None:
        probe("inside a @torch.no_grad() function")

    evaluate()

    previous = torch.is_grad_enabled()
    try:
        # Called as a plain function it changes the mode for the whole thread
        # until someone changes it back: always pair it with a restore.
        torch.set_grad_enabled(False)
        probe("after torch.set_grad_enabled(False) as a function")
    finally:
        torch.set_grad_enabled(previous)
    probe("restored")
    return rows


@demo("What an inference tensor refuses to do")
def inference_tensor_limits() -> dict[str, Any]:
    """The restrictions that pay for inference_mode's speed, with the real messages.

    A tensor created under inference_mode has no version counter, so autograd
    could not notice if it were changed after being saved for backward. Torch
    therefore refuses every use where that could matter.
    """
    with torch.inference_mode():
        frozen = torch.ones(3)
    w = torch.ones(3, requires_grad=True)
    errors = {
        "use in a recorded operation: (w * frozen)": _error(lambda: w * frozen),
        "in-place update outside inference mode: frozen.add_(1)": _error(lambda: frozen.add_(1)),
        "frozen.requires_grad_()": _error(lambda: frozen.requires_grad_()),
        "frozen._version": _error(lambda: frozen._version),
    }
    # The way out named by the messages: a clone made outside is a normal tensor.
    normal = frozen.clone()
    (w * normal).sum().backward()
    with torch.no_grad():
        plain = torch.ones(3)
    return {
        "errors": errors,
        "frozen.is_inference()": frozen.is_inference(),
        "frozen.clone().is_inference()": normal.is_inference(),
        "gradient through the clone": w.grad,
        # no_grad results are ordinary tensors and may be used in a graph later.
        "a no_grad result is an inference tensor": plain.is_inference(),
        "(w * no_grad_result).requires_grad": (w * plain).requires_grad,
    }


# ---------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------


@demo("Tensor hooks")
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


@demo("Hooks on graph nodes")
def node_hooks() -> dict[str, Any]:
    """Hooks, edges and metadata of `torch.autograd.graph.Node`, no modules involved.

    Tensor hooks need the tensor; node hooks work on the graph alone, which is
    what tools use that only see a loss (profilers, attribution, checkpointing).
    """
    log: list[str] = []
    a = torch.tensor([1.0, 2.0], requires_grad=True)
    b = a.exp()
    c = b * a
    loss = c.sum()
    node = c.grad_fn

    # A prehook sees the gradients flowing into the node (w.r.t. its outputs),
    # a hook sees both sides once the node has run.
    node.register_prehook(
        lambda grad_outputs: log.append(f"prehook {node.name()}: grad_outputs {_fmt(grad_outputs)}")
    )
    node.register_hook(
        lambda grad_inputs, grad_outputs: log.append(
            f"hook {node.name()}: grad_inputs {_fmt(grad_inputs)}"
        )
    )
    # metadata is a free dict per node, for tools that annotate a graph.
    node.metadata["note"] = "product of exp(a) and a"

    # A GradientEdge names a place in the graph without holding the tensor, so
    # the gradient of an intermediate can be requested after `b` itself is gone.
    edge = autograd_graph.get_gradient_edge(b)
    # Fires once with the gradients of several tensors together.
    autograd_graph.register_multi_grad_hook(
        (b, c), lambda grads: log.append(f"multi-grad hook: {_fmt(grads)}")
    )

    def after_backward(_grad: torch.Tensor) -> None:
        # Only legal during backward; runs when the whole pass has finished.
        autograd_graph.queue_callback(lambda: log.append("queue_callback: backward finished"))

    a.register_hook(after_backward)
    (grad_b,) = torch.autograd.grad(loss, [edge], retain_graph=True)
    log.append("--- torch.autograd.grad(loss, [edge]) done; now loss.backward() ---")
    loss.backward()

    created: list[str] = []
    # Called for every node at the moment it is built, including the
    # AccumulateGrad node of a leaf the first time the leaf is used.
    with autograd_graph.node_creation_hook(lambda new: created.append(new.name())):
        fresh = torch.ones(2, requires_grad=True)
        (fresh * 2).exp().sum()
    return {
        "log": log,
        "edge": f"GradientEdge(node={edge.node.name()}, output_nr={edge.output_nr})",
        "isinstance(edge, GradientEdge)": isinstance(edge, autograd_graph.GradientEdge),
        "gradient at the edge (dloss/db = a)": grad_b,
        "node.metadata": dict(node.metadata),
        "nodes seen by node_creation_hook": created,
        "queue_callback outside backward": _error(
            lambda: autograd_graph.queue_callback(lambda: None)
        ),
    }


def _fmt(grads: Any) -> str:
    return str([None if g is None else g.tolist() for g in grads])


@demo("Saved tensors and their hooks")
def saved_tensors(rows: int = 256, cols: int = 64, half: bool = True) -> dict[str, Any]:
    """Count what a graph saves for backward, and store it differently.

    `saved_tensors_hooks` intercepts every tensor a node saves: `pack` decides
    what is kept, `unpack` must return a tensor again when backward needs it.
    Here the saved activations are optionally kept in float16 to halve their
    size, at the price of a small gradient error.
    """
    g = torch.Generator().manual_seed(0)
    x = torch.randn(rows, cols, generator=g, requires_grad=True)

    def loss_fn() -> torch.Tensor:
        return (x.exp() * x.sin()).sum()

    (exact,) = torch.autograd.grad(loss_fn(), x)

    packed: list[tuple[str, int]] = []

    def pack(t: torch.Tensor) -> torch.Tensor:
        stored = t.to(torch.float16) if half else t
        packed.append((_shape(t), stored.nbytes))
        return stored

    def unpack(stored: torch.Tensor) -> torch.Tensor:
        # Backward formulas expect the original dtype back.
        return stored.to(torch.float32)

    # The hooks apply to graphs built inside the block; backward may run later.
    with autograd_graph.saved_tensors_hooks(pack, unpack):
        loss = loss_fn()
    (approx,) = torch.autograd.grad(loss, x)

    # save_on_cpu is the ready-made pair: pack moves to CPU memory, unpack moves
    # back to the original device. On a CPU-only machine it changes nothing.
    with autograd_graph.save_on_cpu(pin_memory=False):
        loss = loss_fn()
    (via_cpu,) = torch.autograd.grad(loss, x)

    # Code that relies on saved tensors staying untouched can forbid hooks.
    with autograd_graph.disable_saved_tensors_hooks("saved tensors hooks are disabled here"):
        refusal = _error(lambda: autograd_graph.saved_tensors_hooks(pack, unpack).__enter__())
    return {
        "tensors saved by the graph": len(packed),
        "their shapes": sorted({shape for shape, _ in packed}),
        "bytes held for backward": sum(n for _, n in packed),
        "bytes if kept as float32": len(packed) * x.nbytes,
        "max gradient error from packing": float((approx - exact).abs().max()),
        "max |gradient|": float(exact.abs().max()),
        "save_on_cpu gives the exact gradient": bool(torch.equal(via_cpu, exact)),
        "entering hooks where they are disabled": refusal,
    }


# ---------------------------------------------------------------------------
# In-place operations
# ---------------------------------------------------------------------------


@demo("In-place operations and version counters")
def inplace_and_versions() -> dict[str, Any]:
    """Reproduce "modified by an inplace operation" and read it.

    Every tensor counts its in-place changes in `_version`. A node remembers the
    version of each tensor it saved; if the number differs at backward time the
    saved value is no longer the one the forward pass used, and the engine stops
    rather than return a wrong gradient.
    """
    a = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    b = a.exp()
    versions = {"b._version after exp": b._version}
    # exp's derivative is its own output, so ExpBackward0 saved `b`.
    b.add_(1)
    versions["b._version after b.add_(1)"] = b._version
    broken = _error(lambda: b.sum().backward())

    # The fix is to not overwrite what backward needs: use an out-of-place op.
    b = a.exp()
    (b + 1).sum().backward()
    fixed = a.grad.clone()

    # Not every in-place op is a problem: add's derivative does not use its
    # inputs, so nothing saved changes and backward works.
    c = a * 2
    d = c + 1
    c.add_(5)
    harmless = _error(lambda: d.sum().backward())

    # A detached tensor shares both memory and the version counter.
    e = a.exp()
    e.detach().zero_()
    through_detach = _error(lambda: e.sum().backward())

    # increment_version marks a tensor as changed by hand, for code that
    # writes into its memory behind torch's back (e.g. through a NumPy view).
    t = torch.zeros(2)
    autograd_graph.increment_version(t)

    # This context clones a saved tensor the moment it is about to be
    # overwritten, trading memory for the freedom to mutate.
    a.grad = None
    with autograd_graph.allow_mutation_on_saved_tensors():
        f = a.clone()
        out = (f**2).sum()
        f.sin_()
        out.backward()
    return {
        "versions": versions,
        "backward after overwriting a saved tensor": broken,
        "gradient with the out-of-place fix": fixed,
        "in-place on a tensor no node saved": harmless,
        "in-place through .detach()": through_detach,
        "in-place on a leaf that requires grad": _error(lambda: a.add_(1)),
        "zeros(2)._version after increment_version": t._version,
        "gradient under allow_mutation_on_saved_tensors (2a)": a.grad,
    }


# ---------------------------------------------------------------------------
# Debugging
# ---------------------------------------------------------------------------


@demo("Anomaly detection finds the operation behind a NaN")
def anomaly_detection(check_nan: bool = True) -> dict[str, Any]:
    """A finite loss with a NaN gradient, and how detect_anomaly locates it.

    `where(x > 0, sqrt(x), 0)` is finite at x = 0, but backward still evaluates
    sqrt's derivative there: 0 · inf = NaN. Anomaly mode checks every backward
    function's output and records where each forward operation was called.
    """
    x = torch.tensor([0.0, 4.0], requires_grad=True)

    def loss_fn() -> torch.Tensor:
        return torch.where(x > 0, torch.sqrt(x), 0.0).sum()

    loss = loss_fn()
    silent = torch.autograd.grad(loss, x)[0]

    was_enabled = torch.is_anomaly_enabled()
    was_checking = torch.is_anomaly_check_nan_enabled()
    with warnings.catch_warnings(record=True) as caught:
        # Anomaly mode reports the forward traceback as a warning; record it
        # instead of letting it scroll past in a terminal.
        warnings.simplefilter("always")
        with torch.autograd.detect_anomaly(check_nan=check_nan):
            inside = torch.is_anomaly_enabled()
            message = _error(lambda: loss_fn().backward())
    traceback = next((str(w.message) for w in caught if "Traceback" in str(w.message)), "")

    try:
        # The same switch as a function, e.g. driven by a --debug flag.
        torch.autograd.set_detect_anomaly(True, check_nan=False)
        as_function = (torch.is_anomaly_enabled(), torch.is_anomaly_check_nan_enabled())
    finally:
        # Anomaly mode slows every operation down; never leave it switched on.
        torch.autograd.set_detect_anomaly(was_enabled, check_nan=was_checking)

    # The fix: make the masked branch safe before it is evaluated.
    safe = torch.where(x > 0, torch.sqrt(torch.where(x > 0, x, 1.0)), 0.0).sum()
    return {
        "loss": loss.item(),
        "gradient without anomaly mode": silent,
        "is_anomaly_enabled() inside detect_anomaly": inside,
        f"backward under detect_anomaly(check_nan={check_nan})": message,
        "forward traceback reported": traceback.splitlines()[0] if traceback else "none",
        "traceback names this demo": "loss_fn" in traceback,
        "(enabled, check_nan) after set_detect_anomaly(True, check_nan=False)": as_function,
        "is_anomaly_enabled() afterwards": torch.is_anomaly_enabled(),
        "gradient of the fixed expression": torch.autograd.grad(safe, x)[0],
    }


@demo("Single-threaded backward")
def multithreading() -> dict[str, Any]:
    """Switch the engine's worker threads off for a deterministic backward order.

    With accelerators the engine runs one worker thread per device, so hooks and
    custom Functions may run off the calling thread. Disabling multithreading
    keeps everything on the caller's thread, which makes debuggers, profilers
    and thread-local state behave.
    """
    w = torch.ones(3, requires_grad=True)
    seen: dict[str, bool] = {}

    def run(label: str) -> None:
        caller = threading.get_ident()
        h = w * 2
        h.register_hook(lambda _g: seen.__setitem__(label, threading.get_ident() == caller))
        h.sum().backward()

    before = torch.autograd.is_multithreading_enabled()
    run("hook ran on the calling thread (default)")
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        inside = torch.autograd.is_multithreading_enabled()
        run("hook ran on the calling thread (multithreading off)")
    return {
        "is_multithreading_enabled() by default": before,
        "inside set_multithreading_enabled(False)": inside,
        "restored afterwards": torch.autograd.is_multithreading_enabled(),
        # A CPU-only graph runs on the calling thread in both cases; worker
        # threads only appear for nodes that live on an accelerator.
        **seen,
    }


# ---------------------------------------------------------------------------
# Gradient flow
# ---------------------------------------------------------------------------


@demo("Gradient flow through a small expression")
def gradient_flow(
    w: float = 1.5, x: float = 2.0, b: float = -1.0, target: float = 0.5
) -> dict[str, Any]:
    """Values (forward) and gradients (backward) on every node of one neuron.

    loss = (tanh(w·x + b) − target)². Each node's gradient is the gradient of
    its consumer times the local derivative: the chain rule, one edge at a time.
    """
    leaves = {
        "w": torch.tensor(w, requires_grad=True),
        "x": torch.tensor(x, requires_grad=True),
        "b": torch.tensor(b, requires_grad=True),
    }
    wx = leaves["w"] * leaves["x"]
    z = wx + leaves["b"]
    a = torch.tanh(z)
    err = a - target
    loss = err**2
    named = {**leaves, "w·x": wx, "z = w·x + b": z, "a = tanh(z)": a, "a − target": err}
    named["loss"] = loss
    for t in named.values():
        if not t.is_leaf:
            # Intermediate gradients are dropped unless asked for.
            t.retain_grad()
    loss.backward()

    # Read the structure from the graph instead of repeating it by hand:
    # map each node back to the tensor it produced, then follow next_functions.
    by_node: dict[Any, str] = {}
    for name, t in named.items():
        edge = autograd_graph.get_gradient_edge(t)
        by_node[edge.node] = name
    edges = []
    for name, t in named.items():
        if t.grad_fn is None:
            continue
        for parent, _ in t.grad_fn.next_functions:
            # `target` is a constant: its slot is None and it gets no node.
            if parent is not None:
                edges.append((by_node[parent], name))
    nodes = [
        {
            "name": name,
            "op": "leaf" if t.is_leaf else t.grad_fn.name().removesuffix("Backward0"),
            "value": t.item(),
            "grad": t.grad.item(),
        }
        for name, t in named.items()
    ]
    return {"nodes": nodes, "edges": edges, "target": target}
