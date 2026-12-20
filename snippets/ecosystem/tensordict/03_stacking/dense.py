"""Dense stack and cat

From torch-tour tensordict/03, Stacking, lazy stacks and variable-size data. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t03_stacking.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch


def _samples(lengths: list[int], features: int = 4, seed: int = 0) -> list[Any]:
    """One TensorDict per sequence: tokens (n,), embeddings (n, features), a scalar label.

    The samples have no batch dimension of their own: the sequence length is
    a feature dimension, which is what lets them differ from one another.
    """
    g = torch.Generator().manual_seed(seed)
    return [
        tensordict.TensorDict(
            tokens=torch.randint(1, 10, (n,), generator=g),
            emb=torch.randn(n, features, generator=g),
            label=torch.tensor(i % 2),
        )
        for i, n in enumerate(lengths)
    ]


def dense(dim: int = 0) -> dict[str, Any]:
    """stack adds a batch dimension, cat extends an existing one; both copy into new tensors.

    `torch.stack(tds)` and `tensordict.stack(tds)` are the same call. Every
    input must have the same keys and entry shapes; otherwise stack raises,
    and maybe_dense_stack falls back to a lazy stack instead.
    """
    a = tensordict.TensorDict(
        obs=torch.zeros(3, 2), done=torch.zeros(3, dtype=torch.bool), batch_size=[3]
    )
    b = a.clone().apply_(lambda x: x + 1)
    stacked = tensordict.stack([a, b], dim=dim)
    out: dict[str, Any] = {
        f"stack(dim={dim}) batch_size": list(stacked.batch_size),
        f"stack(dim={dim}) obs shape": list(stacked["obs"].shape),
        "torch.stack gives the same": torch.equal(torch.stack([a, b], dim)["obs"], stacked["obs"]),
        "cat batch_size": list(tensordict.cat([a, b]).batch_size),
        # The stacked tensors are new memory: a write to `a` is not seen.
        "stack copies": stacked["obs"].data_ptr() not in (a["obs"].data_ptr(), b["obs"].data_ptr()),
    }
    ragged = _samples([2, 3])
    try:
        tensordict.stack(ragged)
    except RuntimeError as err:
        out["stack of different shapes"] = f"RuntimeError: {err}"
    out["maybe_dense_stack(same shapes)"] = type(tensordict.maybe_dense_stack([a, b])).__name__
    out["maybe_dense_stack(different shapes)"] = type(tensordict.maybe_dense_stack(ragged)).__name__
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(dense())
