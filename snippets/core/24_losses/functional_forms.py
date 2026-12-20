"""Functional forms: every loss class is a thin wrapper

From torch-tour core/24, Loss and distance functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t24_losses.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def functional_forms(seed: int = 0) -> list[dict[str, Any]]:
    """Each loss module stores its options and calls a function of torch.nn.functional.

    Modules suit `nn.Sequential`-style code and keep options (weights, margins)
    in one place, and buffers such as `weight` move with `.to(device)`; the
    functions suit one-off calls. The results are identical.
    """
    g = torch.Generator().manual_seed(seed)
    r = lambda *shape: torch.randn(*shape, generator=g)  # noqa: E731
    x, y = r(4, 3), r(4, 3)
    prob, bits = torch.rand(4, 3, generator=g), torch.randint(0, 2, (4, 3), generator=g).float()
    labels = torch.tensor([0, 2, 1, 2])
    sign = torch.tensor([1.0, -1.0, 1.0, -1.0])
    multi = torch.tensor([[0, 1, -1], [2, -1, -1], [1, -1, -1], [0, 2, 1]])
    log_probs = r(6, 2, 4).log_softmax(2)
    ctc_args = (torch.tensor([[1, 2], [3, 3]]), torch.tensor([6, 5]), torch.tensor([2, 2]))
    pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = [
        ("l1_loss", nn.L1Loss()(x, y), F.l1_loss(x, y)),
        ("mse_loss", nn.MSELoss()(x, y), F.mse_loss(x, y)),
        ("huber_loss", nn.HuberLoss()(x, y), F.huber_loss(x, y)),
        ("smooth_l1_loss", nn.SmoothL1Loss()(x, y), F.smooth_l1_loss(x, y)),
        ("cross_entropy", nn.CrossEntropyLoss()(x, labels), F.cross_entropy(x, labels)),
        ("nll_loss", nn.NLLLoss()(x, labels), F.nll_loss(x, labels)),
        ("binary_cross_entropy", nn.BCELoss()(prob, bits), F.binary_cross_entropy(prob, bits)),
        (
            "binary_cross_entropy_with_logits",
            nn.BCEWithLogitsLoss()(x, bits),
            F.binary_cross_entropy_with_logits(x, bits),
        ),
        (
            "kl_div",
            nn.KLDivLoss(reduction="batchmean")(x.log_softmax(1), prob),
            F.kl_div(x.log_softmax(1), prob, reduction="batchmean"),
        ),
        ("poisson_nll_loss", nn.PoissonNLLLoss()(x, prob), F.poisson_nll_loss(x, prob)),
        (
            "gaussian_nll_loss",
            nn.GaussianNLLLoss()(x, y, prob),
            F.gaussian_nll_loss(x, y, prob),
        ),
        (
            "margin_ranking_loss",
            nn.MarginRankingLoss()(x[:, 0], y[:, 0], sign),
            F.margin_ranking_loss(x[:, 0], y[:, 0], sign),
        ),
        (
            "hinge_embedding_loss",
            nn.HingeEmbeddingLoss()(x, torch.sign(y)),
            F.hinge_embedding_loss(x, torch.sign(y)),
        ),
        (
            "soft_margin_loss",
            nn.SoftMarginLoss()(x, torch.sign(y)),
            F.soft_margin_loss(x, torch.sign(y)),
        ),
        (
            "multilabel_soft_margin_loss",
            nn.MultiLabelSoftMarginLoss()(x, bits),
            F.multilabel_soft_margin_loss(x, bits),
        ),
        (
            "multilabel_margin_loss",
            nn.MultiLabelMarginLoss()(x, multi),
            F.multilabel_margin_loss(x, multi),
        ),
        ("multi_margin_loss", nn.MultiMarginLoss()(x, labels), F.multi_margin_loss(x, labels)),
        (
            "cosine_embedding_loss",
            nn.CosineEmbeddingLoss()(x, y, sign),
            F.cosine_embedding_loss(x, y, sign),
        ),
        (
            "triplet_margin_loss",
            nn.TripletMarginLoss()(x, y, prob),
            F.triplet_margin_loss(x, y, prob),
        ),
        (
            "triplet_margin_with_distance_loss",
            nn.TripletMarginWithDistanceLoss()(x, y, prob),
            F.triplet_margin_with_distance_loss(x, y, prob),
        ),
        ("ctc_loss", nn.CTCLoss()(log_probs, *ctc_args), F.ctc_loss(log_probs, *ctc_args)),
    ]
    # The module owns a randomly initialized weight; hand that same weight to the function.
    lce = nn.LinearCrossEntropyLoss(3, 5)
    pairs.append(
        (
            "linear_cross_entropy",
            lce(x, labels),
            F.linear_cross_entropy(x, lce.linear.weight, labels),
        )
    )
    return [
        {
            "function": f"F.{name}",
            "module value": round(float(module.detach()), 5),
            "equal": bool(torch.allclose(module, function)),
        }
        for name, module, function in pairs
    ]


if __name__ == "__main__":
    from pprint import pprint

    pprint(functional_forms())
