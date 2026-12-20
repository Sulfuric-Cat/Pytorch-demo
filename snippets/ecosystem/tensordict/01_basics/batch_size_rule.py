"""The batch-size rule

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


def batch_size_rule(envs: int = 3, steps: int = 4, batch_dims: int = 2) -> dict[str, Any]:
    """The batch size must be a prefix of the shape of every entry.

    Everything after the batch dimensions is that entry's own feature shape,
    and the entries may disagree there. Indexing, reshaping and stacking only
    touch the batch dimensions, which is why they must be common to all.
    """
    td = _rollout(envs, steps)
    full = td.batch_size
    out: dict[str, Any] = {"leaf shapes": _shapes(td), "batch_size": list(full)}
    # Shrinking the batch size is always allowed: fewer shared dims is still a prefix.
    td.batch_size = full[:batch_dims]
    out[f"batch_size set to the first {batch_dims} dims"] = list(td.batch_size)
    out["batch_dims, numel()"] = (td.batch_dims, td.numel())
    out["layout"] = {k: (list(v), td.batch_dims) for k, v in _shapes(td).items()}
    # auto_batch_size_ grows it back to the longest common prefix.
    out["auto_batch_size_()"] = list(td.auto_batch_size_().batch_size)
    try:
        # (steps, envs) is not a prefix of (envs, steps, ...): rejected.
        td.batch_size = [steps, envs] if steps != envs else [envs + 1]
    except RuntimeError as err:
        out["setting a non-prefix batch size"] = f"RuntimeError: {str(err).splitlines()[0]}"
    try:
        td["bad"] = torch.zeros(envs + 1)
    except RuntimeError as err:
        out["adding an entry with the wrong leading dims"] = f"RuntimeError: {err}"
    # Batch dimensions can carry names, as in named tensors.
    named = tensordict.TensorDict(
        obs=torch.zeros(envs, steps, 5), batch_size=[envs, steps], names=["env", "time"]
    )
    out["names"] = named.names
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(batch_size_rule())
