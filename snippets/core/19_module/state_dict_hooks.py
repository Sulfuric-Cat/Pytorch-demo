"""State-dict hooks

From torch-tour core/19, Module anatomy, containers and hooks. Runs on its own; needs torch.

Generated from src/torch_tour/core/t19_module.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def state_dict_hooks() -> dict[str, Any]:
    """Hooks that run when a state dict is produced or loaded.

    They are how libraries keep old checkpoints loadable after renaming a layer:
    a load pre-hook rewrites the incoming keys before the strict check runs.
    """
    events: list[str] = []
    model = nn.Linear(2, 1)

    def before_save(module: nn.Module, prefix: str, keep_vars: bool) -> None:
        events.append("state_dict pre-hook")

    def after_save(module: nn.Module, state: dict, prefix: str, local_metadata: dict) -> None:
        # The post-hook may edit the dict in place; here it adds a version tag.
        events.append("state_dict post-hook")
        state[prefix + "format_version"] = torch.tensor(2)

    def before_load(module, state, prefix, local_metadata, strict, missing, unexpected, errors):
        events.append("load pre-hook")
        # Accept checkpoints from before a rename: "w" is the old name of "weight".
        if prefix + "w" in state:
            state[prefix + "weight"] = state.pop(prefix + "w")
        state.pop(prefix + "format_version", None)

    def after_load(module: nn.Module, incompatible: Any) -> None:
        events.append(f"load post-hook (missing={incompatible.missing_keys})")

    handles = [
        model.register_state_dict_pre_hook(before_save),
        model.register_state_dict_post_hook(after_save),
        model.register_load_state_dict_pre_hook(before_load),
        model.register_load_state_dict_post_hook(after_load),
    ]
    saved = model.state_dict()
    old_style = {"w": torch.full((1, 2), 3.0), "bias": torch.zeros(1)}
    model.load_state_dict(old_style)
    # Every register_* call returns a handle; removing it restores normal behaviour.
    for handle in handles:
        handle.remove()
    return {
        "keys produced with the post-hook": list(saved),
        "events": events,
        "weight after loading the old-style checkpoint": model.weight.detach().clone(),
        "keys after removing the hooks": list(model.state_dict()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(state_dict_hooks())
