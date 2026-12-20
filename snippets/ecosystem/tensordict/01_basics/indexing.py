"""Indexing and slicing the batch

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


def _shapes(td: Any) -> dict[str, list[int]]:
    """Full shape of every leaf, under its dotted key, for display."""
    return {
        ".".join(k) if isinstance(k, tuple) else k: list(v.shape)
        for k, v in td.items(include_nested=True, leaves_only=True)
    }


def indexing(index: str = "td[0]") -> dict[str, Any]:
    """Every tensor-style index applies to the batch dimensions of every entry.

    Integers and slices give views (no copy), integer tensors and boolean masks
    give copies, exactly as for a tensor. Assigning a TensorDict to an index
    writes every entry at once.
    """
    td = _rollout()
    mask = td["action"] == 0
    choices = {
        "td[0]": lambda: td[0],
        "td[:, 1:3]": lambda: td[:, 1:3],
        "td[..., -1]": lambda: td[..., -1],
        "td[None]": lambda: td[None],
        "td[torch.tensor([2, 0])]": lambda: td[torch.tensor([2, 0])],
        "td[action == 0] (boolean mask)": lambda: td[mask],
    }
    sub = choices[index]()
    out: dict[str, Any] = {
        "index": index,
        "batch_size before": list(td.batch_size),
        "batch_size after": list(sub.batch_size),
        "leaf shapes after": _shapes(sub),
        # Basic indexing returns views: writing through them changes td.
        "obs shares memory with td": sub["obs"].untyped_storage().data_ptr()
        == td["obs"].untyped_storage().data_ptr(),
    }
    # get_at reads one entry at an index without indexing the whole tensordict.
    out['get_at("action", (1, 2))'] = int(td.get_at("action", (1, 2)))
    td.set_at_("reward", torch.full((4, 1), 9.0), 0)
    out['after set_at_("reward", 9, 0): reward[0]'] = td["reward"][0, :, 0].tolist()
    # Assigning a TensorDict writes all its entries at that index.
    td[1] = td[1].apply(torch.zeros_like)
    out["after td[1] = zeros: obs[1].abs().sum()"] = float(td["obs"][1].abs().sum())
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(indexing())
