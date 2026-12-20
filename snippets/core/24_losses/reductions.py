"""reduction='none' | 'mean' | 'sum', and what 'mean' divides by

From torch-tour core/24, Loss and distance functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t24_losses.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def reductions(seed: int = 0) -> dict[str, Any]:
    """The three reductions, and the cases where "mean" is not the plain average.

    With class weights or ignored targets, CrossEntropyLoss divides by the
    total weight of the targets that count, not by the batch size. KLDivLoss's
    "mean" averages over every element, which is not the KL divergence; use
    "batchmean". The functional l1/mse/huber losses also accept a `weight`
    tensor of per-element weights, but (as installed) they do not agree on what
    the weighted "mean" divides by.
    """
    g = torch.Generator().manual_seed(seed)
    pred, target = torch.randn(4, 3, generator=g), torch.randn(4, 3, generator=g)
    per_element = nn.MSELoss(reduction="none")(pred, target)
    logits = torch.randn(5, 3, generator=g)
    labels = torch.tensor([0, 1, 2, 1, -100])
    weight = torch.tensor([1.0, 2.0, 0.5])
    each = nn.CrossEntropyLoss(weight=weight, reduction="none")(logits, labels)
    counted = labels != -100
    log_q = torch.randn(4, 5, generator=g).log_softmax(1)
    p = torch.randn(4, 5, generator=g).softmax(1)
    kl_rows = (p * (p.log() - log_q)).sum(1)
    element_weight = torch.rand(4, 3, generator=g)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kl_mean = nn.KLDivLoss(reduction="mean")(log_q, p)
    kl_warning = str(caught[0].message).split("'mean' will")[-1] if caught else "none"
    if caught:
        kl_warning = "'mean' will" + kl_warning
    squared, absolute = per_element, (pred - target).abs()
    huber = F.huber_loss(pred, target, reduction="none")
    w = element_weight
    return {
        "MSE reduction='none' shape": tuple(per_element.shape),
        "'mean' == none.mean()": bool(
            torch.isclose(nn.MSELoss()(pred, target), per_element.mean())
        ),
        "'sum' == none.sum()": bool(
            torch.isclose(nn.MSELoss(reduction="sum")(pred, target), per_element.sum())
        ),
        # ignore_index (default -100): that row gets loss 0 and is not counted.
        "CE per-sample, last target ignored": [round(float(v), 4) for v in each],
        "CE 'mean' == sum / total weight of counted targets": bool(
            torch.isclose(
                nn.CrossEntropyLoss(weight=weight)(logits, labels),
                each.sum() / weight[labels[counted]].sum(),
            )
        ),
        "CE 'mean' == plain average (it is not)": bool(
            torch.isclose(nn.CrossEntropyLoss(weight=weight)(logits, labels), each.mean())
        ),
        "KL 'batchmean' == mean of per-row KL": bool(
            torch.isclose(nn.KLDivLoss(reduction="batchmean")(log_q, p), kl_rows.mean())
        ),
        "KL 'mean' == per-row KL / number of classes": bool(
            torch.isclose(kl_mean, kl_rows.mean() / 5)
        ),
        "warning for KL 'mean'": kl_warning,
        "KL log_target=True gives the same": bool(
            torch.isclose(
                F.kl_div(log_q, p.log(), reduction="batchmean", log_target=True),
                kl_rows.mean(),
            )
        ),
        # Observed in 2.15: mse_loss and l1_loss divide by the sum of the weights
        # (a weighted average), huber_loss by the number of elements.
        "F.mse_loss(weight=w) == sum(w * err²) / sum(w)": bool(
            torch.isclose(F.mse_loss(pred, target, weight=w), (w * squared).sum() / w.sum())
        ),
        "F.l1_loss(weight=w) == sum(w * |err|) / sum(w)": bool(
            torch.isclose(F.l1_loss(pred, target, weight=w), (w * absolute).sum() / w.sum())
        ),
        "F.huber_loss(weight=w) == mean(w * huber)": bool(
            torch.isclose(F.huber_loss(pred, target, weight=w), (w * huber).mean())
        ),
        "F.huber_loss(weight=w) == sum(w * huber) / sum(w)": bool(
            torch.isclose(F.huber_loss(pred, target, weight=w), (w * huber).sum() / w.sum())
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(reductions())
