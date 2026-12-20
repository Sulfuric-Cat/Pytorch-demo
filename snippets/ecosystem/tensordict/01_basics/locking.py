"""Locking: a fixed set of keys

From torch-tour tensordict/01, TensorDict basics: batch size, keys, indexing. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t01_basics.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch


def _rollout(envs: int = 3, steps: int = 4, obs_dim: int = 5, seed: int = 0) -> Any:
    """A tiny rollout: `envs` environments times `steps` time steps."""
    g = torch.Generator().manual_seed(seed)
    return tensordict.TensorDict(
        obs=torch.randn(envs, steps, obs_dim, generator=g),
        action=torch.randint(0, 3, (envs, steps), generator=g),
        reward=torch.randn(envs, steps, 1, generator=g),
        next={"obs": torch.randn(envs, steps, obs_dim, generator=g)},
        batch_size=[envs, steps],
    )


def locking() -> dict[str, Any]:
    """A locked TensorDict refuses new keys and deletions but allows in-place writes.

    Locking catches typos (`td["rewrad"] = ...` silently adding a key) and lets
    code that caches keys rely on them. Modules and environments in TorchRL
    lock their outputs for this reason.
    """
    td = _rollout().lock_()
    out: dict[str, Any] = {
        "is_locked": td.is_locked,
        # The lock propagates to nested tensordicts.
        'td["next"].is_locked': td["next"].is_locked,
    }
    try:
        td["rewrad"] = torch.zeros(3, 4, 1)
    except RuntimeError as err:
        out["adding a key"] = f"RuntimeError: {err}"
    # set_ writes into the existing tensor, so the key set does not change.
    before = td["reward"]
    td.set_("reward", torch.ones(3, 4, 1))
    out['set_("reward", ...) on a locked td'] = "allowed, same tensor: " + str(
        td["reward"] is before
    )
    # unlock_ works as a context manager that relocks on exit.
    with td.unlock_():
        td["done"] = torch.zeros(3, 4, dtype=torch.bool)
        out["inside `with td.unlock_()`"] = td.is_locked
    out["after the with block"] = td.is_locked
    out["keys now"] = list(td.keys())
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(locking())
