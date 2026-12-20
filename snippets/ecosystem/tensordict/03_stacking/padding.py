"""Padding with masks, and unpadding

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


def padding(n: int = 6, max_len: int = 10, seed: int = 0) -> dict[str, Any]:
    """pad_sequence pads every entry to the longest sample and records where the data is.

    The masks are what a model needs to ignore the padding (in attention, in
    a loss). unpad_sequence uses them to recover the original samples.
    `pad` grows the batch dimensions of one TensorDict, for example to a
    fixed size that a compiled model expects.
    """
    lengths = _lengths(n, max_len, seed)
    # pad_sequence pads along pad_dim and cannot pad scalars, so the scalar
    # labels are left out here and kept separately.
    samples = [s.exclude("label") for s in _samples(lengths)]
    padded = tensordict.pad_sequence(samples, pad_dim=0, padding_value=0, return_mask=True)
    restored = tensordict.unpad_sequence(padded)
    one = samples[0].auto_batch_size_()
    grown = tensordict.pad(one, [1, 2], value=-1)
    return {
        "lengths": lengths,
        "padded": repr(padded),
        "tokens (padded)": padded["tokens"],
        "masks/tokens": padded["masks", "tokens"],
        "unpad_sequence round trip": all(
            torch.equal(r["tokens"], s["tokens"])
            for r, s in zip(restored.tensordicts, samples, strict=True)
        ),
        "pad(sample 0, [1, 2], value=-1)['tokens']": grown["tokens"].tolist(),
        "pad batch_size": f"{list(one.batch_size)} -> {list(grown.batch_size)}",
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(padding())
