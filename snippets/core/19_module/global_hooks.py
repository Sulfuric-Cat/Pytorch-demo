"""Global hooks: one hook for every module in the process

From torch-tour core/19, Module anatomy, containers and hooks. Runs on its own; needs torch.

Generated from src/torch_tour/core/t19_module.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn.modules import module as module_hooks


def global_hooks() -> dict[str, Any]:
    """The hooks in `torch.nn.modules.module` fire for all modules, present and future.

    Profilers and debuggers use them to trace a model they did not build. They
    are process-wide state, so they are removed in a `finally` block.
    """
    calls: list[str] = []
    registrations: list[str] = []

    def forward_pre(module: nn.Module, args: tuple) -> None:
        calls.append(f"forward-pre {type(module).__name__}")

    def forward(module: nn.Module, args: tuple, output: Any) -> None:
        calls.append(f"forward {type(module).__name__}")

    def backward_pre(module: nn.Module, grad_output: tuple) -> None:
        calls.append(f"backward-pre {type(module).__name__}")

    def backward(module: nn.Module, grad_input: tuple, grad_output: tuple) -> None:
        calls.append(f"backward {type(module).__name__}")

    def on_parameter(module: nn.Module, name: str, param: Any) -> None:
        registrations.append(f"parameter {type(module).__name__}.{name}")

    def on_buffer(module: nn.Module, name: str, buffer: Any) -> None:
        registrations.append(f"buffer {type(module).__name__}.{name}")

    def on_module(module: nn.Module, name: str, child: nn.Module) -> None:
        registrations.append(f"module {type(module).__name__}.{name}")

    handles = [
        module_hooks.register_module_forward_pre_hook(forward_pre),
        module_hooks.register_module_forward_hook(forward),
        module_hooks.register_module_full_backward_pre_hook(backward_pre),
        module_hooks.register_module_full_backward_hook(backward),
        module_hooks.register_module_parameter_registration_hook(on_parameter),
        module_hooks.register_module_buffer_registration_hook(on_buffer),
        module_hooks.register_module_module_registration_hook(on_module),
    ]
    try:
        # Built after registering: construction itself triggers the registration hooks.
        model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
        model(torch.randn(4, 2, requires_grad=True)).sum().backward()
    finally:
        for handle in handles:
            handle.remove()
    seen = len(calls)
    model(torch.randn(4, 2))
    return {
        "registration events": registrations,
        "call events": calls,
        "events after the hooks were removed": len(calls) - seen,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(global_hooks())
