"""Reshaping the batch dimensions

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


def reshaping(op: str = "reshape(-1)") -> dict[str, Any]:
    """Shape operations rewrite the batch dimensions and carry each entry's features along.

    `td.reshape(-1)` on a (3, 4) batch turns obs (3, 4, 5) into (12, 5) and
    action (3, 4) into (12,): one call, consistent for every entry.
    """
    td = _rollout()
    ops = {
        "reshape(-1)": lambda: td.reshape(-1),
        "view(12)": lambda: td.view(12),
        "permute(1, 0)": lambda: td.permute(1, 0),
        "transpose(0, 1)": lambda: td.transpose(0, 1),
        "unsqueeze(0)": lambda: td.unsqueeze(0),
        "unsqueeze(-1).squeeze(-1)": lambda: td.unsqueeze(-1).squeeze(-1),
        "flatten(0, 1)": lambda: td.flatten(0, 1),
        "flatten(0, 1).unflatten(0, (2, 6))": lambda: td.flatten(0, 1).unflatten(0, (2, 6)),
        "expand(2, 3, 4)": lambda: td.expand(2, 3, 4),
    }
    result = ops[op]()
    return {
        "op": op,
        "batch_size": f"{list(td.batch_size)} -> {list(result.batch_size)}",
        "leaf shapes": {k: f"{_shapes(td)[k]} -> {v}" for k, v in _shapes(result).items()},
        # view, permute, transpose, unsqueeze and expand never copy.
        "obs shares storage": result["obs"].untyped_storage().data_ptr()
        == td["obs"].untyped_storage().data_ptr(),
        # Splitting along a batch dim gives tensordicts, not tensors.
        "split(2, dim=1) sizes": [list(p.batch_size) for p in td.split(2, dim=1)],
        "unbind(0) count": len(td.unbind(0)),
        "chunk(3, dim=0) sizes": [list(p.batch_size) for p in td.chunk(3, dim=0)],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(reshaping())
