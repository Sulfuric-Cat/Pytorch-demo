"""select, exclude, update and set versus set_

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


def editing() -> dict[str, Any]:
    """Pick, drop and write keys, and know when a write replaces the tensor.

    `set` (and `td[key] = value`) stores the new tensor object: old references
    no longer see the TensorDict. `set_` and `update_` copy into the existing
    tensor in place: references stay valid and autograd/compile see the same
    storage, but the key must already exist.
    """
    td = _rollout()
    out: dict[str, Any] = {
        'select("obs", ("next", "obs"))': list(td.select("obs", ("next", "obs")).keys(True, True)),
        'exclude("obs")': list(td.exclude("obs").keys()),
        # split_keys returns the selected part and the rest in one call.
        'split_keys(["obs"])': [list(p.keys()) for p in td.split_keys(["obs"])],
    }
    # Both select and exclude return new TensorDicts holding the same tensors.
    out["select shares tensors"] = td.select("obs")["obs"] is td["obs"]

    ref = td["reward"]
    td.set("reward", torch.ones(3, 4, 1))
    out["after set: old reference is td['reward']"] = ref is td["reward"]
    out["after set: old reference mean (unchanged)"] = round(float(ref.mean()), 3)

    ref = td["reward"]
    td.set_("reward", torch.full((3, 4, 1), 7.0))
    out["after set_: old reference is td['reward']"] = ref is td["reward"]
    out["after set_: old reference sees 7"] = float(ref.mean())
    try:
        td.set_("missing", torch.zeros(3, 4))
    except KeyError as err:
        out["set_ on a missing key"] = f"KeyError: {err}"

    # update adds and replaces keys; update_ only writes into existing ones.
    td.update({"done": torch.zeros(3, 4, dtype=torch.bool)})
    out["update added"] = "done" in td
    try:
        td.update_({"new": torch.zeros(3, 4)})
    except KeyError as err:
        out["update_ with a new key"] = f"KeyError: {err}"
    out["setdefault returns the existing tensor"] = td.setdefault("done", None) is td["done"]
    out["pop returns the tensor"] = list(td.pop("done").shape)
    td.rename_key_("action", "act")
    td.del_(("next", "obs"))
    out["keys after rename_key_ and del_"] = list(td.keys(True))
    # clone copies the tensors; a clone never shares memory with its source.
    out["clone shares obs"] = td.clone()["obs"].data_ptr() == td["obs"].data_ptr()
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(editing())
