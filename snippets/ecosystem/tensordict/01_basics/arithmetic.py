"""Arithmetic, comparisons and reductions

From torch-tour tensordict/01, TensorDict basics: batch size, keys, indexing. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t01_basics.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch


def _shapes(td: Any) -> dict[str, list[int]]:
    """Full shape of every leaf, under its dotted key, for display."""
    return {
        ".".join(k) if isinstance(k, tuple) else k: list(v.shape)
        for k, v in td.items(include_nested=True, leaves_only=True)
    }


def arithmetic(dim: str = "0") -> dict[str, Any]:
    """Math on a TensorDict runs leaf by leaf; reductions can collapse the batch too.

    Binary operations match leaves by key. A reduction over batch dims
    (`dim=0`) returns a TensorDict with a smaller batch; `dim="feature"`
    reduces each leaf over its own feature dims instead; `reduce=True` sums
    everything into one tensor.
    """
    g = torch.Generator().manual_seed(0)
    td = tensordict.TensorDict(
        a=torch.randn(3, 4, generator=g),
        b={"c": torch.randn(3, 4, 2, generator=g)},
        batch_size=[3, 4],
    )
    other = td.clone()
    other.mul_(0.5)
    reductions = {
        "0": lambda: td.sum(dim=0),
        "1": lambda: td.sum(dim=1),
        "(0, 1)": lambda: td.sum(dim=(0, 1)),
        '"feature"': lambda: td.sum(dim="feature"),
        "None (all)": lambda: td.sum(),
    }
    reduced = reductions[dim]()
    eq = td == td.clone()
    return {
        # Float rounding makes (x + 1) - x differ from 1 in the last bits,
        # hence a tolerance rather than ==.
        "(td + 1) - td is 1 for every leaf": bool(
            ((td + 1) - td - 1).abs().max(reduce=True) < 1e-6
        ),
        "td * other matches leaf by leaf": bool(
            torch.equal((td * other)["b", "c"], td["b", "c"] * other["b", "c"])
        ),
        "abs().exp().clamp(max=2): max": float(td.abs().exp().clamp(max=2).max(reduce=True)),
        "lerp(other, 0.5) halfway": bool(
            torch.allclose(td.lerp(other, 0.5)["a"], (td["a"] + other["a"]) / 2)
        ),
        # where picks per element between two tensordicts using a mask.
        "where(a > 0, td, 0): negatives zeroed": float(
            td.where(td["a"] > 0, 0.0)["a"].clamp(max=0).abs().sum()
        ),
        # == gives a TensorDict of booleans; .all() collapses it to a bool.
        "type(td == td.clone())": type(eq).__name__,
        "(td == td.clone()).all()": bool(eq.all()),
        "(td > 0).any()": bool((td > 0).any()),
        f"sum(dim={dim}) batch_size": list(reduced.batch_size),
        f"sum(dim={dim}) leaf shapes": _shapes(reduced),
        "mean(reduce=True)": float(td.mean(reduce=True)),
        "norm() per leaf": {k: round(float(v), 3) for k, v in td.norm().items(True, True)},
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(arithmetic())
