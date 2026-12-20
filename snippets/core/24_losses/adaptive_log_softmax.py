"""AdaptiveLogSoftmaxWithLoss: cheap softmax for skewed vocabularies

From torch-tour core/24, Loss and distance functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t24_losses.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def adaptive_log_softmax(
    n_classes: int = 1000, cutoff_1: int = 50, cutoff_2: int = 300, seed: int = 0
) -> dict[str, Any]:
    """Frequent classes get a full-size output layer, rare ones share smaller clusters.

    The head scores the `cutoff_1` most frequent classes plus one entry per
    tail cluster; a tail class's probability is P(cluster) x P(class | cluster),
    computed from a projection to a smaller dimension (divided by `div_value`
    per cluster). Classes must be numbered by frequency, most frequent first.
    """
    torch.manual_seed(seed)
    in_features = 64
    # Cutoffs must be increasing and below n_classes; duplicates are not allowed.
    cutoffs = sorted({min(cutoff_1, n_classes - 2), min(cutoff_2, n_classes - 1)})
    adaptive = nn.AdaptiveLogSoftmaxWithLoss(in_features, n_classes, cutoffs=cutoffs)
    h = torch.randn(8, in_features)
    target = torch.tensor([0, 1, 5, cutoffs[0], cutoffs[0] + 3, n_classes - 1, 2, 7])
    out = adaptive(h, target)
    log_prob = adaptive.log_prob(h)
    full = in_features * n_classes
    return {
        "returns": type(out).__name__ + str(tuple(out._fields)),
        "output = log-prob of each target": bool(
            torch.allclose(out.output, log_prob[torch.arange(8), target], atol=1e-5)
        ),
        "loss == -mean(output)": bool(torch.isclose(out.loss, -out.output.mean())),
        "log_prob sums to 1 over all classes": bool(
            torch.allclose(log_prob.exp().sum(1), torch.ones(8), atol=1e-4)
        ),
        "predict == log_prob.argmax": bool(torch.equal(adaptive.predict(h), log_prob.argmax(1))),
        "head size (shortlist + clusters)": adaptive.head_size,
        "parameters": sum(p.numel() for p in adaptive.parameters()),
        "parameters of a full Linear(in, n_classes)": full,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(adaptive_log_softmax())
