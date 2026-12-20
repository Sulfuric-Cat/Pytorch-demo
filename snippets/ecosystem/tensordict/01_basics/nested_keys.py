"""Nested keys and the tuple-key syntax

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


def nested_keys() -> dict[str, Any]:
    """A nested TensorDict is addressed with a tuple of strings.

    `td["next", "obs"]` reads the "obs" entry of the nested "next" TensorDict.
    flatten_keys turns the tree into flat keys joined by a separator (useful
    for logging or for formats without nesting); unflatten_keys reverses it.
    """
    td = _rollout()
    NestedKey = tensordict.NestedKey
    flat = td.flatten_keys()
    out: dict[str, Any] = {
        "keys()": list(td.keys()),
        "keys(include_nested=True)": list(td.keys(include_nested=True)),
        "keys(True, leaves_only=True)": list(td.keys(True, leaves_only=True)),
        'td["next", "obs"] is td.get(("next", "obs"))': td["next", "obs"]
        is td.get(("next", "obs")),
        'td["next"]["obs"] is the same tensor': td["next"]["obs"] is td["next", "obs"],
        # get() returns None for a missing key (or the default you pass).
        'td.get("missing")': repr(td.get("missing")),
        'td.get("missing", 0)': td.get("missing", 0),
        # NestedKey is a type for annotations and isinstance checks.
        'isinstance(("a", "b"), NestedKey)': isinstance(("a", "b"), NestedKey),
        'isinstance(("a", 1), NestedKey)': isinstance(("a", 1), NestedKey),
        # Tuples of tuples flatten to one key.
        'unravel_key(("a", ("b", ("c",))))': tensordict.unravel_key(("a", ("b", ("c",)))),
        "unravel_key_list": tensordict.unravel_key_list(["a", ("b", ("c",))]),
        "KEY_SEPARATOR": tensordict.KEY_SEPARATOR,
        "flatten_keys()": list(flat.keys()),
        'flatten_keys("/")': list(td.flatten_keys("/").keys()),
        "unflatten_keys() round trip": sorted(flat.unflatten_keys().keys(True, True), key=str)
        == sorted(td.keys(True, True), key=str),
        # The leaves are shared, not copied, by flatten_keys.
        "flatten_keys shares the tensors": flat["next.obs"] is td["next", "obs"],
    }
    out["tree"] = [
        (k if isinstance(k, tuple) else (k,), list(v.shape[td.batch_dims :]))
        for k, v in td.items(include_nested=True, leaves_only=True)
    ]
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(nested_keys())
