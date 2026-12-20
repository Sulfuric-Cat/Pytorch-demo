"""Operations on jagged nested tensors

From torch-tour core/11, Masked and nested tensors. Runs on its own; needs torch.

Generated from src/torch_tour/core/t11_masked_nested.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def _ragged(lengths: list[int], features: int, seed: int = 0) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(n, features, generator=g) for n in lengths]


def nested_operations(features: int = 4, seed: int = 0) -> dict[str, Any]:
    """Which everyday operations work on an NJT, and the ragged-structure rule.

    Pointwise ops and layers that act on the last dimension just work, because
    they run on the packed `values`. Reductions over the ragged dimension
    are per sequence and ignore padding by construction.
    """
    lengths = [3, 5, 2]
    seqs = _ragged(lengths, features, seed)
    nested = torch.nested
    nt = nested.nested_tensor(seqs, layout=torch.jagged)
    linear = nn.Linear(features, 6)
    padded = nested.to_padded_tensor(nt, 0.0)
    # The padded mean must divide by the true length, not by the padded one.
    true_mean = padded.sum(dim=1) / torch.tensor(lengths)[:, None]
    softmaxed = torch.softmax(nt, dim=1)
    out: dict[str, Any] = {
        "nt.sin().shape": str(nt.sin().shape),
        "nn.Linear(4, 6)(nt).shape": str(linear(nt).shape),
        "nt.sum(dim=-1).shape": str(nt.sum(dim=-1).shape),
        "nt.mean(dim=1)  (over the ragged dim)": nt.mean(dim=1),
        "equals padded.sum(1) / lengths": bool(torch.allclose(nt.mean(dim=1), true_mean)),
        "padded.mean(dim=1) is wrong for short rows": bool(
            not torch.allclose(padded.mean(dim=1), true_mean)
        ),
        "softmax over the ragged dim: each sequence sums to 1": [
            round(float(t.sum(dim=0)[0]), 5) for t in softmaxed.unbind()
        ],
        "torch.cat([nt, nt], dim=2).shape": str(torch.cat([nt, nt], dim=2).shape),
        "nt.transpose(1, 2).shape": str(nt.transpose(1, 2).shape),
    }
    try:
        nt.sum(dim=0)
    except RuntimeError as err:
        out["nt.sum(dim=0)"] = "RuntimeError: " + str(err).split(".")[0]
    # Two NJTs are compatible only if they share the very same offsets tensor.
    twin = nested.nested_tensor(seqs, layout=torch.jagged)
    try:
        nt + twin
    except RuntimeError as err:
        out["nt + nested_tensor(same seqs)"] = "RuntimeError: " + str(err)
    # The documented workaround: build the second one on nt's offsets.
    partner = nested.nested_tensor_from_jagged(torch.ones_like(nt.values()), offsets=nt.offsets())
    out["nt + nested_tensor_from_jagged(..., offsets=nt.offsets())"] = str((nt + partner).shape)
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(nested_operations())
