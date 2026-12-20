"""Memory: padded versus lazy versus nested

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


def _lengths(n: int, max_len: int, seed: int, spread: str = "uniform") -> list[int]:
    """Sequence lengths in 1..max_len, drawn from one of three shapes of distribution."""
    g = torch.Generator().manual_seed(seed)
    if spread == "long tail":
        # Mostly short with a few long ones, as with sentences or episodes.
        raw = torch.empty(n).exponential_(generator=g) * max_len / 8
    elif spread == "nearly equal":
        raw = max_len * (0.9 + 0.1 * torch.rand(n, generator=g))
    else:
        raw = torch.rand(n, generator=g) * max_len
    return raw.ceil().clamp(1, max_len).int().tolist()


def _bytes(t: torch.Tensor) -> int:
    if t.is_nested:
        # A jagged nested tensor stores its values back to back plus one
        # offset per sample.
        return t.values().numel() * t.element_size() + t.offsets().numel() * 8
    return t.numel() * t.element_size()


def memory(
    n: int = 64, max_len: int = 200, features: int = 16, spread: str = "uniform", seed: int = 0
) -> dict[str, Any]:
    """Padding costs memory in proportion to the spread of lengths.

    A lazy stack stores exactly the samples. A padded batch stores
    n * max(lengths) positions. A jagged nested tensor stores the samples back
    to back plus offsets, and is still one tensor a model can consume. One
    long sample among short ones is the worst case for padding.
    """
    lengths = _lengths(n, max_len, seed, spread)
    samples = _samples(lengths, features)
    stack = tensordict.lazy_stack(samples)
    lazy_bytes = sum(_bytes(s["tokens"]) + _bytes(s["emb"]) for s in samples)
    padded = sum(_bytes(stack.get(k, as_padded_tensor=True)) for k in ("tokens", "emb"))
    nested = sum(
        _bytes(stack.get(k, as_nested_tensor=True, layout=torch.jagged)) for k in ("tokens", "emb")
    )
    # torch.nested.nested_tensor builds the same jagged layout from a list.
    direct = torch.nested.nested_tensor([s["emb"] for s in samples], layout=torch.jagged)
    return {
        "lengths": lengths,
        "bytes": {"lazy stack": lazy_bytes, "padded": padded, "nested (jagged)": nested},
        "padding overhead": round(padded / lazy_bytes, 2),
        "share of padded positions": round(1 - sum(lengths) / (n * max(lengths)), 3),
        "nested_tensor matches the lazy stack": torch.equal(
            direct.values(), stack.get("emb", as_nested_tensor=True, layout=torch.jagged).values()
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(memory())
