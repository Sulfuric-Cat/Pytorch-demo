"""AdaptiveLogSoftmaxWithLoss: a cheaper softmax for huge vocabularies

From torch-tour core/21, Activations, normalization, dropout and linear layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t21_activations_norms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def adaptive_log_softmax(
    classes: int = 1000, features: int = 64, div_value: float = 4.0, seed: int = 0
) -> dict[str, Any]:
    """Split the classes into a frequent head and rarer tail clusters.

    Frequent classes get full-size weights; each tail cluster gets a projection
    that is `div_value` times narrower than the one before. A target in the head
    costs one small softmax; only tail targets pay for a second one. It assumes
    class 0 is the most frequent and the labels are sorted by frequency.
    """
    torch.manual_seed(seed)
    cutoffs = [classes // 10, classes // 2]
    layer = nn.AdaptiveLogSoftmaxWithLoss(features, classes, cutoffs=cutoffs, div_value=div_value)
    x = torch.randn(6, features)
    target = torch.tensor([0, 1, cutoffs[0] - 1, cutoffs[0], cutoffs[1], classes - 1])
    # The module is a layer and a loss in one: it returns the log-probability
    # of each target and their mean negative as the loss.
    result = layer(x, target)
    full = layer.log_prob(x)
    return {
        "cutoffs": cutoffs,
        "head outputs (head classes + one per tail cluster)": layer.head.out_features,
        "tail cluster projection widths": [tail[0].out_features for tail in layer.tail],
        "parameters": sum(p.numel() for p in layer.parameters()),
        "parameters of a full Linear(features, classes)": features * classes,
        "forward returns": type(result).__name__ + str(tuple(result._fields)),
        "output shape (log-prob of each target)": tuple(result.output.shape),
        "loss == -mean(output)": bool(torch.isclose(result.loss, -result.output.mean())),
        "log_prob shape (all classes)": tuple(full.shape),
        "log_prob rows are distributions": bool(
            torch.allclose(full.exp().sum(dim=1), torch.ones(6), atol=1e-4)
        ),
        "output == log_prob gathered at the target": bool(
            torch.allclose(full.gather(1, target[:, None])[:, 0], result.output, atol=1e-5)
        ),
        "predict == log_prob.argmax": bool(torch.equal(layer.predict(x), full.argmax(dim=1))),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(adaptive_log_softmax())
