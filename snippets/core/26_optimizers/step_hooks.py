"""Step hooks and state-dict hooks

From torch-tour core/26, Optimizers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t26_optimizers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.optim.optimizer import (
    register_optimizer_step_post_hook,
    register_optimizer_step_pre_hook,
)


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(step_hooks())
