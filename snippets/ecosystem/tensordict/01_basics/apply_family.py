"""apply, apply_ and named_apply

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


def apply_family(scale: float = 2.0) -> dict[str, Any]:
    """Run a function on every leaf; the result keeps the tree structure.

    apply is the tensordict version of a dict comprehension over every
    (nested) leaf. Returning None drops a leaf, other tensordicts can be passed
    to get matching leaves side by side, and `batch_size=` lets the function
    change the batch shape.
    """
    td = _rollout()
    out: dict[str, Any] = {}
    scaled = td.apply(lambda x: x * scale if x.is_floating_point() else x)
    out["apply(x * scale): reward[0, 0]"] = (
        float(td["reward"][0, 0]),
        float(scaled["reward"][0, 0]),
    )
    # Leaves of a second tensordict arrive as extra arguments, matched by key.
    diff = td.apply(
        lambda a, b: (a - b).abs().max() if a.is_floating_point() else None, scaled, batch_size=[]
    )
    out["apply(fn, other): max |td - scaled|"] = {k: float(v) for k, v in diff.items(True, True)}
    # Returning None removes the leaf; filter_empty drops emptied sub-tensordicts.
    floats = td.apply(lambda x: x if x.is_floating_point() else None)
    out["apply returning None for ints: keys"] = list(floats.keys(True, True))
    # named_apply also passes the key, here as a tuple for nested entries.
    seen: list[Any] = []

    def visit(name: Any, x: torch.Tensor) -> torch.Tensor:
        seen.append(name)
        # A top-level key arrives as a string, a nested one as a tuple.
        leaf = name[-1] if isinstance(name, tuple) else name
        return x.mean(-1) if leaf == "obs" else x

    pooled = td.named_apply(visit, nested_keys=True)
    out["named_apply visited"] = seen
    out["named_apply: obs pooled over features"] = _shapes(pooled)
    # A function that removes the batch dims needs a new batch_size.
    summary = td.apply(lambda x: x.float().mean((0, 1)), batch_size=[])
    out["apply(mean over batch, batch_size=[])"] = _shapes(summary)
    # apply_ rewrites the leaves in place: same tensors, new values.
    before = td["reward"]
    td.apply_(lambda x: x.clamp(min=0) if x.is_floating_point() else x)
    out["apply_ keeps the tensor objects"] = td["reward"] is before
    out["min reward after apply_(clamp)"] = float(td["reward"].min())
    # exclude leaves an empty "next"; filter_empty_ removes it.
    emptied = td.exclude(("next", "obs"))
    out["after exclude(('next', 'obs'))"] = list(emptied.keys())
    out["after filter_empty_()"] = list(emptied.filter_empty_().keys())
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(apply_family())
