"""Distance functions: cosine similarity, pairwise distance, pdist

From torch-tour core/24, Loss and distance functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t24_losses.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def distances(p: float = 2.0, seed: int = 0) -> dict[str, Any]:
    """Similarity and distance between vectors, row by row or all pairs.

    `CosineSimilarity` / `PairwiseDistance` compare row i of one batch with
    row i of another (broadcasting allowed). `F.pdist` returns all pairwise
    distances within ONE batch as a condensed vector (the upper triangle,
    row by row), the same numbers as `torch.cdist(x, x)` above the diagonal.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(6, 3, generator=g)
    y = torch.randn(6, 3, generator=g)
    cos = nn.CosineSimilarity(dim=1)(x, y)
    dist = nn.PairwiseDistance(p=p)(x, y)
    condensed = F.pdist(x, p=p)
    full = torch.cdist(x, x, p=p)
    rows, cols = torch.triu_indices(6, 6, offset=1)
    # Broadcasting a (6, 1, 3) against (1, 6, 3) gives the full similarity matrix.
    all_pairs = F.cosine_similarity(x.unsqueeze(1), x.unsqueeze(0), dim=-1)
    eps_check = nn.PairwiseDistance(p=p, eps=1e-6)(x, x)
    return {
        "similarity matrix": all_pairs,
        "facts": {
            "CosineSimilarity == x.y / (|x| |y|)": bool(
                torch.allclose(cos, (x * y).sum(1) / (x.norm(dim=1) * y.norm(dim=1)), atol=1e-6)
            ),
            "F.cosine_similarity == module": bool(torch.equal(F.cosine_similarity(x, y), cos)),
            f"PairwiseDistance(p={p:g}) == ||x - y + eps||_p": bool(
                torch.allclose(dist, torch.linalg.vector_norm(x - y + 1e-6, ord=p, dim=1))
            ),
            "F.pairwise_distance == module": bool(
                torch.equal(F.pairwise_distance(x, y, p=p), dist)
            ),
            # eps is added to the difference to avoid dividing by zero in the gradient.
            "distance of a point to itself (eps=1e-6, 3 dims)": round(float(eps_check[0]), 8),
            "keepdim=True shape": tuple(nn.PairwiseDistance(keepdim=True)(x, y).shape),
            "pdist length = n(n-1)/2": (len(condensed), 6 * 5 // 2),
            "pdist == cdist upper triangle": bool(
                torch.allclose(condensed, full[rows, cols], atol=1e-5)
            ),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(distances())
