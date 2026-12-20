"""EmbeddingBag: look up and reduce in one step

From torch-tour core/22, Recurrent layers, embeddings and sequences. Runs on its own; needs torch.

Generated from src/torch_tour/core/t22_recurrent.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def embedding_bag(mode: str = "mean", seed: int = 0) -> dict[str, Any]:
    """Pool the embeddings of variable-length bags without padding.

    The input is one flat list of indices plus `offsets` that say where each
    bag starts. It computes the same as Embedding followed by sum / mean / max,
    without materializing the per-token embeddings: the classic layer for
    bag-of-words text models and for the sparse features of recommenders.
    """
    torch.manual_seed(seed)
    bag = nn.EmbeddingBag(10, 3, mode=mode)
    flat = torch.tensor([1, 2, 4, 5, 4, 3, 2, 9])
    offsets = torch.tensor([0, 4, 5])  # bags: [1,2,4,5], [4], [3,2,9]
    out = bag(flat, offsets)

    table = nn.Embedding.from_pretrained(bag.weight.detach())
    pieces = [table(flat[0:4]), table(flat[4:5]), table(flat[5:8])]
    reduce = {
        "sum": lambda t: t.sum(dim=0),
        "mean": lambda t: t.mean(dim=0),
        "max": lambda t: t.amax(dim=0),
    }[mode]
    by_hand = torch.stack([reduce(p) for p in pieces])

    facts: dict[str, Any] = {
        "bags": [flat[0:4].tolist(), flat[4:5].tolist(), flat[5:8].tolist()],
        "output shape (bags, embedding_dim)": tuple(out.shape),
        f"== Embedding followed by {mode}": bool(torch.allclose(out, by_hand, atol=1e-6)),
        "F.embedding_bag == layer": bool(
            torch.equal(F.embedding_bag(flat, bag.weight, offsets, mode=mode), out)
        ),
        # A 2-D input is a batch of equal-length bags and needs no offsets.
        "2-D input (2 bags of 3)": tuple(bag(torch.tensor([[1, 2, 3], [4, 5, 6]])).shape),
    }
    if mode == "sum":
        # per_sample_weights turns the sum into a weighted sum (e.g. TF-IDF
        # weights). It is only implemented for mode='sum'.
        weights = torch.tensor([1.0, 0.0, 0.0, 0.0, 2.0, 0.5, 0.5, 0.0])
        weighted = bag(flat, offsets, per_sample_weights=weights)
        expected = torch.stack(
            [(p * w[:, None]).sum(0) for p, w in zip(pieces, weights.split([4, 1, 3]), strict=True)]
        )
        facts["per_sample_weights == weighted sum"] = bool(
            torch.allclose(weighted, expected, atol=1e-6)
        )
    else:
        try:
            bag(flat, offsets, per_sample_weights=torch.ones(8))
        except (NotImplementedError, RuntimeError, ValueError) as err:
            facts[f"per_sample_weights with mode='{mode}'"] = type(err).__name__
    # include_last_offset: offsets has one extra entry, the end of the last bag
    # (the CSR convention), which makes empty trailing bags expressible.
    csr = nn.EmbeddingBag.from_pretrained(bag.weight.detach(), mode=mode, include_last_offset=True)
    facts["include_last_offset: offsets [0, 4, 5, 8] gives"] = tuple(
        csr(flat, torch.tensor([0, 4, 5, 8])).shape
    )
    # padding_idx entries are skipped by the reduction (and not counted by mean).
    skip = nn.EmbeddingBag.from_pretrained(bag.weight.detach(), mode=mode, padding_idx=9)
    without_nine = torch.stack([reduce(pieces[0]), reduce(pieces[1]), reduce(table(flat[5:7]))])
    facts["padding_idx=9: index 9 is ignored"] = bool(
        torch.allclose(skip(flat, offsets), without_nine, atol=1e-6)
    )
    return {"output": out, "facts": facts}


if __name__ == "__main__":
    from pprint import pprint

    pprint(embedding_bag())
