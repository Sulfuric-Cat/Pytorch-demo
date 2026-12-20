"""Loading optimizer state by parameter name

From torch-tour core/27, LR schedulers and weight averaging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t27_schedulers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import torch
from torch import nn


class _OneLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(3, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class _TwoLayers(nn.Module):
    """The same layer twice, as when one expert is split into two."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(3, 4)
        self.fc2 = nn.Linear(3, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.fc1(x) + self.fc2(x)) / 2


def named_parameter_state() -> dict[str, Any]:
    """Use parameter names to load optimizer state into a model that changed.

    An optimizer built from `named_parameters()` writes the names into its
    state_dict. `load_state_dict` still matches by position, so the names only
    help through a `register_load_state_dict_pre_hook` that rewrites the saved
    state. Two cases from the docs: the same parameters in another order, and
    one layer duplicated into two.
    """
    torch.manual_seed(0)
    model = _OneLayer()
    optimizer = torch.optim.SGD(model.named_parameters(), lr=0.01, momentum=0.9)
    model(torch.randn(8, 3)).square().mean().backward()
    optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    weight_buffer = saved["state"][0]["momentum_buffer"]
    out: dict[str, Any] = {
        "param_names in the saved state": saved["param_groups"][0]["param_names"]
    }

    def by_name(lookup: dict[str, str]) -> Callable[[torch.optim.Optimizer, dict], dict]:
        """A hook that fills each parameter's state from the saved entry named by `lookup`."""

        def adapt(target: torch.optim.Optimizer, loaded: dict) -> dict:
            adapted = copy.deepcopy(target.state_dict())
            saved_group, new_group = loaded["param_groups"][0], adapted["param_groups"][0]
            # Hyperparameters travel with the checkpoint too.
            for key, value in saved_group.items():
                if key not in ("params", "param_names"):
                    new_group[key] = value
            for param_id, name in zip(new_group["params"], new_group["param_names"], strict=True):
                position = saved_group["param_names"].index(lookup[name])
                saved_id = saved_group["params"][position]
                if saved_id in loaded["state"]:
                    adapted["state"][param_id] = copy.deepcopy(loaded["state"][saved_id])
            return adapted

        return adapt

    # --- Case 1: same parameters, passed in the opposite order ---
    reordered = list(model.named_parameters())[::-1]  # bias first, then weight
    positional = torch.optim.SGD(reordered, lr=0.01, momentum=0.9)
    positional.load_state_dict(copy.deepcopy(saved))
    # Without a hook, position 0 of the saved state lands on the bias.
    out["no hook: shape of the buffer given to the bias"] = tuple(
        positional.state[model.fc.bias]["momentum_buffer"].shape
    )
    named = torch.optim.SGD(reordered, lr=0.01, momentum=0.9)
    named.register_load_state_dict_pre_hook(
        by_name({"fc.weight": "fc.weight", "fc.bias": "fc.bias"})
    )
    named.load_state_dict(copy.deepcopy(saved))
    out["with hook: shape of the buffer given to the bias"] = tuple(
        named.state[model.fc.bias]["momentum_buffer"].shape
    )

    # --- Case 2: one layer became two; both start from the old layer's state ---
    wider = _TwoLayers()
    optimizer2 = torch.optim.SGD(wider.named_parameters(), lr=0.5, momentum=0.9)
    optimizer2.register_load_state_dict_pre_hook(
        by_name(
            {
                "fc1.weight": "fc.weight",
                "fc1.bias": "fc.bias",
                "fc2.weight": "fc.weight",
                "fc2.bias": "fc.bias",
            }
        )
    )
    optimizer2.load_state_dict(copy.deepcopy(saved))
    out["fc1 and fc2 both got fc's momentum buffer"] = bool(
        torch.equal(optimizer2.state[wider.fc1.weight]["momentum_buffer"], weight_buffer)
        and torch.equal(optimizer2.state[wider.fc2.weight]["momentum_buffer"], weight_buffer)
    )
    # Copies, not one shared tensor: the two layers will diverge from here on.
    out["the two buffers are separate tensors"] = (
        optimizer2.state[wider.fc1.weight]["momentum_buffer"]
        is not optimizer2.state[wider.fc2.weight]["momentum_buffer"]
    )
    out["lr after loading (the saved 0.01 replaced 0.5)"] = optimizer2.param_groups[0]["lr"]
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(named_parameter_state())
