"""Selective checkpointing: choose per operator what is saved

From torch-tour core/18, Gradient checkpointing. Runs on its own; needs torch.

Generated from src/torch_tour/core/t18_checkpoint.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import (
    CheckpointPolicy,
    SelectiveCheckpointContext,
    checkpoint,
    create_selective_checkpoint_contexts,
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


if __name__ == "__main__":
    from pprint import pprint

    pprint(selective_checkpointing())
