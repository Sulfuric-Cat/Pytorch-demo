"""core/18 · Gradient checkpointing.

Backward needs the activations of the forward pass, so a deep network keeps all
of them in memory until the gradient is done. Checkpointing keeps only a few and
recomputes the rest during backward: less memory, more compute, same gradient.
It is how models that do not fit are trained anyway, and its pitfalls (code that
runs twice, randomness, inputs without grad) are easy to hit.

Docs: https://docs.pytorch.org/docs/stable/checkpoint.html
"""

from __future__ import annotations

import functools
import warnings
import weakref
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import (
    CheckpointPolicy,
    GraphExecGroup,
    SelectiveCheckpointContext,
    checkpoint,
    checkpoint_sequential,
    create_selective_checkpoint_contexts,
    set_checkpoint_debug_enabled,
    set_checkpoint_early_stop,
)

from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/18",
    title="Gradient checkpointing",
    summary=(
        "Trading compute for memory with torch.utils.checkpoint: what is held and what "
        "is recomputed, measured on CPU; segments of a sequential model; early stop, "
        "debug mode and selective checkpointing; and the pitfalls of running code twice."
    ),
    apis=(
        Api("torch.utils.checkpoint.checkpoint"),
        Api("torch.utils.checkpoint.checkpoint_sequential"),
        Api("torch.utils.checkpoint.set_checkpoint_early_stop"),
        Api("torch.utils.checkpoint.set_checkpoint_debug_enabled"),
        Api("torch.utils.checkpoint.create_selective_checkpoint_contexts"),
        Api("torch.utils.checkpoint.CheckpointPolicy"),
        Api("torch.utils.checkpoint.SelectiveCheckpointContext"),
        Api("torch.utils.checkpoint.GraphExecGroup"),
        Api("torch.autograd.graph.region_activation_memory_budget", stability="prototype"),
    ),
    docs=("https://docs.pytorch.org/docs/stable/checkpoint.html",),
)


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


class _Recorder(TorchDispatchMode):
    """Record the name of every operator that runs while the mode is active.

    A dispatch mode sees each operator call after autograd has handled it, so
    used around `backward()` it lists both the gradient formulas and whatever
    checkpoint recomputes. The base class lives in a private module, but it is
    the mechanism selective checkpointing itself is built on.
    """

    def __init__(self) -> None:
        super().__init__()
        self.ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(func.__name__.split(".")[0])
        return func(*args, **(kwargs or {}))


# ---------------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------------


@demo("checkpoint: recompute instead of remember")
def checkpoint_basics() -> dict[str, Any]:
    """One block of a network, with and without `checkpoint`.

    The checkpointed call keeps only the block's inputs. When backward reaches
    the block it runs the function a second time to get the activations back,
    uses them and drops them. The gradients are the same.
    """
    torch.manual_seed(0)
    block = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 8), nn.Tanh())
    x = torch.randn(4, 8)
    runs = {"count": 0}

    def run_block(inp: torch.Tensor) -> torch.Tensor:
        runs["count"] += 1
        return block(inp)

    run_block(x).sum().backward()
    plain = [p.grad.clone() for p in block.parameters()]
    block.zero_grad()

    runs["count"] = 0
    # use_reentrant=False is the implementation the docs recommend; it has to
    # be passed explicitly (see below for what happens otherwise).
    out = checkpoint(run_block, x, use_reentrant=False)
    after_forward = runs["count"]
    out.sum().backward()
    after_backward = runs["count"]
    checkpointed = [p.grad.clone() for p in block.parameters()]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        legacy = checkpoint(run_block, x)
    omitted = str(caught[0].message) if caught else "no warning"

    # Called without a function, checkpoint returns a decorator.
    @checkpoint(use_reentrant=False)
    def decorated(inp: torch.Tensor) -> torch.Tensor:
        return block(inp)

    return {
        "function executions after forward": after_forward,
        "function executions after backward": after_backward,
        "gradients identical to the plain run": all(
            torch.equal(a, b) for a, b in zip(plain, checkpointed, strict=True)
        ),
        "warning when use_reentrant is omitted": omitted,
        # Omitted means the old reentrant variant: the forward ran under
        # no_grad, and with an input that does not require grad the output has
        # no graph at all (see the pitfalls demo).
        "output.requires_grad when it is omitted": legacy.requires_grad,
        "output.requires_grad with use_reentrant=False": out.requires_grad,
        "decorator form gives the same output": bool(torch.equal(decorated(x), out)),
    }


@demo("Memory against compute: the segments of checkpoint_sequential")
def segment_sweep(
    segments: int = 4, depth: int = 16, width: int = 64, batch: int = 32
) -> dict[str, Any]:
    """Measure what a deep sequential model holds for backward, and what it reruns.

    Memory is measured without a GPU by tracking the storage of every layer
    output with a weak reference: an output that is still alive after the
    forward pass is being held for backward. Compute is counted by a wrapper
    around each layer. `segments=0` means no checkpointing.
    """

    class Ledger:
        def __init__(self) -> None:
            self.storages: list[tuple[weakref.ref, int]] = []
            self.executions = 0

        def record(self, out: torch.Tensor) -> None:
            # The storage, not the tensor object: autograd may keep the data
            # alive through a different tensor that shares it.
            storage = out.untyped_storage()
            self.storages.append((weakref.ref(storage), storage.nbytes()))

        def alive_bytes(self) -> int:
            return sum(size for ref, size in self.storages if ref() is not None)

    class Counted(nn.Module):
        def __init__(self, inner: nn.Module, ledger: Ledger) -> None:
            super().__init__()
            self.inner, self.ledger = inner, ledger

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            # Counted on entry: a recomputation may be cut short inside the
            # layer by early stop, and it still has to count as an execution.
            self.ledger.executions += 1
            out = self.inner(inp)
            self.ledger.record(out)
            return out

    def measure(n_segments: int) -> tuple[dict[str, Any], torch.Tensor]:
        # Same seed for every run: identical weights, so gradients can be compared.
        torch.manual_seed(0)
        ledger = Ledger()
        model = nn.Sequential(
            *[
                Counted(nn.Sequential(nn.Linear(width, width), nn.Tanh()), ledger)
                for _ in range(depth)
            ]
        )
        x = torch.randn(batch, width)
        if n_segments == 0:
            loss = model(x).sum()
        else:
            loss = checkpoint_sequential(model, n_segments, x, use_reentrant=False).sum()
        # Only `loss` is referenced now: whatever is alive, the graph holds.
        held = ledger.alive_bytes()
        forward_runs = ledger.executions
        loss.backward()
        row = {
            "segments": n_segments,
            "activations held": held // (batch * width * 4),
            "kilobytes held": held / 1024,
            "layer executions": ledger.executions,
            "of which recomputed": ledger.executions - forward_runs,
            "alive after backward": ledger.alive_bytes(),
        }
        return row, model[0].inner[0].weight.grad.clone()

    counts = sorted({s for s in (1, 2, 4, 8, 16, 32, depth, segments) if 1 <= s <= depth})
    threads = torch.get_num_threads()
    try:
        # Many tiny matrix products: spreading each over several threads costs
        # more in hand-over than it saves, above all on a busy machine.
        torch.set_num_threads(1)
        baseline, reference = measure(0)
        rows, same = [baseline], True
        for count in counts:
            row, gradient = measure(count)
            rows.append(row)
            same = same and torch.allclose(gradient, reference, atol=1e-6)
    finally:
        torch.set_num_threads(threads)
    chosen = next(r for r in rows if r["segments"] == min(max(segments, 0), depth))
    # checkpoint_sequential checkpoints every segment but the last. So one input
    # is held per checkpointed segment after the first (the model input is not
    # an activation), plus every activation of the last segment.
    size = depth // max(chosen["segments"], 1)
    last = depth - size * (max(chosen["segments"], 1) - 1)
    return {
        "rows": rows,
        "chosen": chosen,
        "expected held = (segments - 1) + layers in the last segment": (
            depth if chosen["segments"] == 0 else chosen["segments"] - 1 + last
        ),
        "gradients identical for every segment count": bool(same),
        "bytes per activation": batch * width * 4,
    }


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------


@demo("Early stop: recompute only as far as needed")
def early_stop() -> dict[str, Any]:
    """`set_checkpoint_early_stop` and the `early_stop` argument.

    The function is exp → sin → ·2. Backward needs exp's output twice: for
    exp's own derivative and as the input sin saved. The multiplication by a
    constant needs nothing, so the recomputation can stop the moment sin has
    saved its input.
    """
    x = torch.randn(3, generator=torch.Generator().manual_seed(0), requires_grad=True)
    reached: list[str] = []

    def f(inp: torch.Tensor) -> torch.Tensor:
        reached.append("exp")
        a = inp.exp()
        reached.append("sin")
        b = a.sin()
        reached.append("times two")
        c = b * 2
        reached.append("return")
        return c

    def recomputed(make_output: Callable[[], torch.Tensor]) -> list[str]:
        out = make_output()
        reached.clear()
        out.sum().backward()
        return list(reached)

    default = recomputed(lambda: checkpoint(f, x, use_reentrant=False))
    per_call = recomputed(lambda: checkpoint(f, x, use_reentrant=False, early_stop=False))

    def under_context() -> torch.Tensor:
        # The context has to be active during the forward call only; it
        # overrides the argument for every checkpoint inside it.
        with set_checkpoint_early_stop(False):
            return checkpoint(f, x, use_reentrant=False)

    return {
        "lines reached during recomputation (default)": default,
        "with early_stop=False": per_call,
        "under set_checkpoint_early_stop(False)": recomputed(under_context),
        # Code after the stop point does not run a second time. Side effects
        # placed there (logging, counters) therefore happen once, not twice.
        "the function returned during recomputation": "return" in default,
    }


@demo("When the recomputation differs: the determinism check and debug mode")
def recompute_mismatch(debug: bool = False, lines: int = 14) -> dict[str, Any]:
    """A function that behaves differently the second time it runs.

    Checkpointing is only correct if the recomputation repeats the forward pass.
    The built-in check compares shapes, dtypes and devices of the recomputed
    tensors, nothing more: a different shape raises `CheckpointError`, different
    values of the same shape go through and give a wrong gradient.
    """
    x = torch.randn(2, 3, generator=torch.Generator().manual_seed(0), requires_grad=True)
    state = {"calls": 0}

    def other_shape(inp: torch.Tensor) -> torch.Tensor:
        state["calls"] += 1
        # Stands for any dependence on global state: a flag, a counter, a cache.
        source = inp if state["calls"] == 1 else inp[:1]
        return source.exp().sin()

    def other_values(inp: torch.Tensor) -> torch.Tensor:
        state["calls"] += 1
        scale = 1.0 if state["calls"] == 1 else 2.0
        return (inp * scale).exp().sin()

    def backward_of(fn: Callable[[torch.Tensor], torch.Tensor]) -> str:
        state["calls"] = 0
        x.grad = None
        # The context overrides the debug= argument of every checkpoint inside.
        # Debug mode captures native stack traces, and the unwinder may warn
        # about frames it cannot read; that noise is not part of the lesson.
        with warnings.catch_warnings(), set_checkpoint_debug_enabled(debug):
            warnings.simplefilter("ignore", UserWarning)
            out = checkpoint(fn, x, use_reentrant=False)
            return _error(lambda: out.sum().backward())

    shape_error = backward_of(other_shape)
    silent = backward_of(other_values)
    wrong = x.grad.clone()
    (right,) = torch.autograd.grad((x.exp().sin()).sum(), x)
    shown = shape_error.splitlines()
    return {
        "different shape": "\n".join(shown[:lines]),
        "lines in the full message": len(shown),
        # Debug mode records every operator of both runs with its stack trace.
        "message lists the operators of both runs": "aten.exp" in shape_error,
        "different values, same shape": silent,
        "gradient is right in that case": bool(torch.allclose(wrong, right)),
    }


@demo("Selective checkpointing: choose per operator what is saved")
def selective_checkpointing(save: str = "exp") -> dict[str, Any]:
    """`create_selective_checkpoint_contexts` with a policy function.

    Plain checkpointing recomputes everything. A policy can keep the outputs of
    chosen operators, typically the expensive ones (a matmul, an attention
    block), so only the cheap rest is recomputed. The function here is
    exp → sin → exp → cos; the operators that run during backward are recorded.
    """
    x = torch.randn(4, generator=torch.Generator().manual_seed(0), requires_grad=True)
    consulted: list[str] = []
    wanted = {
        "exp": [torch.ops.aten.exp.default],
        "sin": [torch.ops.aten.sin.default],
        "nothing": [],
    }[save]

    def f(inp: torch.Tensor) -> torch.Tensor:
        return inp.exp().sin().exp().cos()

    def policy(ctx: SelectiveCheckpointContext, op, *args, **kwargs) -> CheckpointPolicy:
        # Called once per operator during the forward pass. ctx.op_output is
        # the result just computed, in case the decision depends on its size.
        consulted.append(f"{op.name()} -> {tuple(ctx.op_output.shape)}")
        if op in wanted:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    def backward_ops(context_fn: Callable | None) -> tuple[list[str], torch.Tensor]:
        kwargs = {} if context_fn is None else {"context_fn": context_fn}
        out = checkpoint(f, x, use_reentrant=False, **kwargs)
        x.grad = None
        with _Recorder() as recorder:
            out.sum().backward()
        forward_ops = [op for op in recorder.ops if op in ("exp", "sin", "cos")]
        return forward_ops, x.grad.clone()

    plain_ops, plain_grad = backward_ops(None)
    selective_ops, selective_grad = backward_ops(
        functools.partial(create_selective_checkpoint_contexts, policy)
    )
    # A list of operators is shorthand for "MUST_SAVE these, PREFER_RECOMPUTE the rest".
    list_ops, _ = backward_ops(functools.partial(create_selective_checkpoint_contexts, wanted))

    def mutate_cached() -> None:
        def g(inp: torch.Tensor) -> torch.Tensor:
            a = inp.exp()
            b = a.sin()
            # Overwrites a tensor the cache is holding for backward.
            a.add_(1)
            return b * a

        contexts = functools.partial(
            create_selective_checkpoint_contexts, [torch.ops.aten.exp.default]
        )
        checkpoint(g, x, use_reentrant=False, context_fn=contexts).sum().backward()

    (reference,) = torch.autograd.grad(f(x).sum(), x)
    return {
        "policy was asked about": consulted,
        "policies": [policy.name for policy in CheckpointPolicy],
        # The sin and cos at the end of each list are the derivative formulas
        # of cos and sin running, not recomputation of the forward pass.
        "exp/sin/cos calls during backward, plain checkpoint": plain_ops,
        f"... with MUST_SAVE for {save}": selective_ops,
        "... with the list shorthand": list_ops,
        "operator calls the policy avoided": len(plain_ops) - len(selective_ops),
        "gradients equal the uncheckpointed ones": bool(
            torch.allclose(plain_grad, reference) and torch.allclose(selective_grad, reference)
        ),
        "mutating a cached tensor": _error(mutate_cached),
    }


@demo("Several backward calls: GraphExecGroup")
def graph_exec_group() -> dict[str, Any]:
    """Share one recomputation between backward calls.

    Every backward call that reaches a checkpointed region recomputes it. When
    several gradients are taken through the same region one after another (one
    per output, say), the calls can be grouped so the region is recomputed once.
    The calls must not need the same saved tensor.
    """
    x = torch.randn(3, generator=torch.Generator().manual_seed(0), requires_grad=True)
    runs = {"count": 0}

    def two_heads(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        runs["count"] += 1
        return inp.exp().sin(), inp.cos().exp()

    def shared_trunk(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trunk = inp.exp()
        return trunk.sin(), trunk.cos()

    def gradients(grouped: bool) -> tuple[int, list[torch.Tensor]]:
        first, second = checkpoint(two_heads, x, use_reentrant=False)
        runs["count"] = 0
        if grouped:
            with GraphExecGroup():
                g1 = torch.autograd.grad(first.sum(), x, retain_graph=True)[0]
                g2 = torch.autograd.grad(second.sum(), x)[0]
        else:
            g1 = torch.autograd.grad(first.sum(), x, retain_graph=True)[0]
            g2 = torch.autograd.grad(second.sum(), x)[0]
        return runs["count"], [g1, g2]

    separate_runs, separate = gradients(grouped=False)
    grouped_runs, grouped = gradients(grouped=True)

    def overlapping() -> None:
        first, second = checkpoint(shared_trunk, x, use_reentrant=False)
        with GraphExecGroup():
            # Both heads need the saved output of exp: the calls overlap.
            torch.autograd.grad(first.sum(), x, retain_graph=True)
            torch.autograd.grad(second.sum(), x)

    return {
        "recomputations, two separate backward calls": separate_runs,
        "recomputations inside one GraphExecGroup": grouped_runs,
        "same gradients": all(torch.equal(a, b) for a, b in zip(separate, grouped, strict=True)),
        "calls that need the same saved tensor": _error(overlapping).split(" If you are")[0],
    }


# ---------------------------------------------------------------------------
# Pitfalls
# ---------------------------------------------------------------------------


@demo("Pitfalls: inputs without grad, randomness, side effects")
def pitfalls() -> dict[str, Any]:
    """Three ways checkpointing changes results, each measured.

    All three follow from the same fact: the function runs again during
    backward, and (in the reentrant variant) the first run is not recorded.
    """
    torch.manual_seed(0)
    layer = nn.Linear(3, 3)
    data = torch.randn(2, 3)

    # 1. The reentrant variant runs the forward under no_grad and reconnects the
    #    graph through the inputs. Data does not require grad, so for the FIRST
    #    layer of a model nothing connects, and its weights get no gradient.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = checkpoint(layer, data, use_reentrant=True)
    with_grad = data.clone().requires_grad_()
    no_grad_input = {
        "reentrant: warning": str(caught[0].message) if caught else "no warning",
        "reentrant: output.requires_grad": out.requires_grad,
        "non-reentrant: output.requires_grad": checkpoint(
            layer, data, use_reentrant=False
        ).requires_grad,
        # It also supports backward() only, not autograd.grad or inputs=:
        # parameters get their gradient as a side effect of an inner backward().
        "reentrant with torch.autograd.grad": _error(
            lambda: torch.autograd.grad(
                checkpoint(layer, with_grad, use_reentrant=True).sum(), with_grad
            )
        ),
    }

    # 2. Randomness. The recomputation must draw the same dropout mask as the
    #    forward pass, so checkpoint saves and restores the RNG state around it
    #    (preserve_rng_state=True). Switching that off makes the mask differ.
    drop = nn.Dropout(0.5)
    randomness = {}
    for preserve in (True, False):
        torch.manual_seed(0)
        x = torch.ones(1000, requires_grad=True)
        out = checkpoint(
            lambda inp: drop(inp) * inp, x, use_reentrant=False, preserve_rng_state=preserve
        )
        kept = out.detach() != 0
        out.sum().backward()
        # d/dx of mask·2x·x is non-zero exactly where the forward mask kept x.
        randomness[f"preserve_rng_state={preserve}: gradient matches the forward mask"] = bool(
            torch.equal(x.grad != 0, kept)
        )

    # 3. Side effects happen twice: Python counters, logging, and BatchNorm's
    #    running statistics, which are updated by the recomputation as well.
    norm = nn.BatchNorm1d(3)
    calls = []

    def with_side_effects(inp: torch.Tensor) -> torch.Tensor:
        calls.append("called")
        return norm(inp)

    out = checkpoint(with_side_effects, data.clone().requires_grad_(), use_reentrant=False)
    after_forward = (len(calls), int(norm.num_batches_tracked))
    out.sum().backward()
    return {
        "inputs that do not require grad": no_grad_input,
        "randomness": randomness,
        "side effects": {
            "(function calls, BatchNorm batches tracked) after forward": after_forward,
            "after backward": (len(calls), int(norm.num_batches_tracked)),
        },
    }


# ---------------------------------------------------------------------------
# Under torch.compile
# ---------------------------------------------------------------------------


@demo(
    "Compiled graphs: region_activation_memory_budget",
    slow=True,
    requires=("inductor",),
    fast={"depth": 3, "budgets": (1.0, 0.0)},
)
def compiled_memory_budget(
    depth: int = 6, width: int = 32, budgets: tuple[float, ...] = (1.0, 0.5, 0.0)
) -> dict[str, Any]:
    """Let the compiler decide what to save, given a memory budget.

    Under `torch.compile` the forward and backward graphs are known in advance,
    so the save-or-recompute decision is made by a partitioner instead of by
    wrapping functions. The budget is a ratio: 1.0 saves what the default
    strategy saves, 0.0 saves as little as full checkpointing of the region.
    Prototype feature; it raises outside a compiled region.
    """
    from torch.autograd.graph import region_activation_memory_budget

    torch.manual_seed(0)
    layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth)])
    x = torch.randn(16, width)
    owned = {p.data_ptr() for p in layers.parameters()} | {x.data_ptr()}

    def make(budget: float) -> Callable[[torch.Tensor], torch.Tensor]:
        def forward(inp: torch.Tensor) -> torch.Tensor:
            # The context must cover every operation of the compiled graph.
            with region_activation_memory_budget(budget):
                for layer in layers:
                    inp = torch.tanh(layer(inp))
                return inp.sum()

        return forward

    rows, reference, same = [], None, True
    try:
        for budget in budgets:
            # A fresh compile per budget: the decision is baked into the graph.
            torch.compiler.reset()
            loss = torch.compile(make(budget))(x)
            # The compiled backward is one node; its saved tensors are what the
            # partitioner chose to keep. Parameters and the input are alive
            # anyway, so only the remaining tensors count as activation memory.
            activations = [t for t in loss.grad_fn.saved_tensors if t.data_ptr() not in owned]
            layers.zero_grad()
            loss.backward()
            gradient = layers[0].weight.grad.clone()
            reference = gradient if reference is None else reference
            same = same and torch.allclose(gradient, reference, atol=1e-6)
            rows.append(
                {
                    "budget": budget,
                    "activations saved": len(activations),
                    "kilobytes saved": sum(t.nbytes for t in activations) / 1024,
                }
            )
    finally:
        # Compiled code is cached process-wide; do not leave this demo's behind.
        torch.compiler.reset()
    return {
        "rows": rows,
        "gradients identical for every budget": bool(same),
        "outside torch.compile": _error(lambda: region_activation_memory_budget(0.5).__enter__()),
    }
