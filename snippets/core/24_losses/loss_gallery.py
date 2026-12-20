"""Every loss as a curve, checked against its formula

From torch-tour core/24, Loss and distance functions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t24_losses.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def _curve(
    sweep: torch.Tensor,
    torch_fn: Callable[[torch.Tensor], torch.Tensor],
    formula: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[list[float], float]:
    """Evaluate a loss at every sweep point (one call per point) and its formula."""
    values = torch.stack([torch_fn(t).detach().reshape(()) for t in sweep])
    return values.tolist(), float((values - formula(sweep).detach()).abs().max())


def _loss_specs(group: str) -> list[tuple[str, str, torch.Tensor, Callable, Callable, str]]:
    """(panel, curve, sweep, loss at one point t, closed-form formula over the sweep, x label).

    Every loss is reduced to a function of one number t, so that it can be drawn;
    the formula column is the textbook definition, written independently.
    """
    s = torch.linspace(-3, 3, 61)
    prob = torch.linspace(0.01, 0.99, 50)
    zero, one = torch.tensor(0.0), torch.tensor(1.0)
    specs: list[tuple[str, str, torch.Tensor, Callable, Callable, str]] = []
    add = specs.append
    if group == "regression":
        # Input t, target 0, so t is the error.
        x = "prediction - target"
        add(("L1Loss", "|t|", s, lambda t: nn.L1Loss()(t, zero), lambda t: t.abs(), x))
        add(("MSELoss", "t²", s, lambda t: nn.MSELoss()(t, zero), lambda t: t**2, x))
        for d in (0.5, 1.0, 2.0):
            add(
                (
                    "HuberLoss",
                    f"delta={d}",
                    s,
                    lambda t, d=d: nn.HuberLoss(delta=d)(t, zero),
                    lambda t, d=d: torch.where(t.abs() < d, 0.5 * t**2, d * (t.abs() - 0.5 * d)),
                    x,
                )
            )
            add(
                (
                    "SmoothL1Loss",
                    f"beta={d}",
                    s,
                    lambda t, d=d: nn.SmoothL1Loss(beta=d)(t, zero),
                    lambda t, d=d: torch.where(t.abs() < d, 0.5 * t**2 / d, t.abs() - 0.5 * d),
                    x,
                )
            )
        for y in (0.0, 1.0, 3.0):
            # log_input=True: the input is the log of the Poisson rate.
            add(
                (
                    "PoissonNLLLoss",
                    f"count y={y:g}",
                    s,
                    lambda t, y=y: nn.PoissonNLLLoss()(t, torch.tensor(y)),
                    lambda t, y=y: torch.exp(t) - y * t,
                    "log rate",
                )
            )
        for var in (0.25, 1.0, 4.0):
            add(
                (
                    "GaussianNLLLoss",
                    f"var={var}",
                    s,
                    lambda t, var=var: nn.GaussianNLLLoss()(
                        t.view(1), zero.view(1), torch.tensor([var])
                    ),
                    lambda t, var=var: 0.5 * (math.log(var) + t**2 / var),
                    "predicted mean - target",
                )
            )
    elif group == "classification":
        logits = lambda t: torch.stack([t, zero, zero]).unsqueeze(0)  # noqa: E731
        lse = lambda t: torch.log(torch.exp(t) + 2)  # noqa: E731
        x = "logit of class 0"
        for target in (0, 1):
            add(
                (
                    "CrossEntropyLoss",
                    f"target class {target}",
                    s,
                    lambda t, c=target: nn.CrossEntropyLoss()(logits(t), torch.tensor([c])),
                    lambda t, c=target: lse(t) - (t if c == 0 else 0),
                    x,
                )
            )
        add(
            (
                "CrossEntropyLoss",
                "target 0, label_smoothing=0.2",
                s,
                lambda t: nn.CrossEntropyLoss(label_smoothing=0.2)(logits(t), torch.tensor([0])),
                # 0.8 * (-log p_0) + 0.2 * mean over classes of (-log p_j).
                lambda t: 0.8 * (lse(t) - t) + 0.2 * (lse(t) - t / 3),
                x,
            )
        )
        # One linear layer of weight [[1], [0], [0]] turns input t into those logits.
        lce = nn.LinearCrossEntropyLoss(1, 3)
        with torch.no_grad():
            lce.linear.weight.copy_(torch.tensor([[1.0], [0.0], [0.0]]))
        add(
            (
                "LinearCrossEntropyLoss",
                "input t, weight [1, 0, 0]",
                s,
                lambda t: lce(t.view(1, 1), torch.tensor([0])),
                lambda t: lse(t) - t,
                "input feature",
            )
        )
        add(
            (
                "NLLLoss",
                "target class 0",
                prob,
                lambda p: nn.NLLLoss()(
                    torch.stack([p, 1 - p]).log().unsqueeze(0), torch.tensor([0])
                ),
                lambda p: -p.log(),
                "probability of the target class",
            )
        )
        for y in (1.0, 0.0):
            add(
                (
                    "BCELoss",
                    f"y={y:g}",
                    prob,
                    lambda p, y=y: nn.BCELoss()(p, torch.tensor(y)),
                    lambda p, y=y: -(y * p.log() + (1 - y) * (1 - p).log()),
                    "predicted probability",
                )
            )
            add(
                (
                    "BCEWithLogitsLoss",
                    f"y={y:g}",
                    s,
                    lambda t, y=y: nn.BCEWithLogitsLoss()(t, torch.tensor(y)),
                    lambda t, y=y: y * F.softplus(-t) + (1 - y) * F.softplus(t),
                    "logit",
                )
            )
            add(
                (
                    "SoftMarginLoss",
                    f"y={2 * y - 1:+g}",
                    s,
                    lambda t, y=y: nn.SoftMarginLoss()(t, torch.tensor(2 * y - 1)),
                    lambda t, y=y: torch.log1p(torch.exp(-(2 * y - 1) * t)),
                    "score",
                )
            )
        add(
            (
                "BCEWithLogitsLoss",
                "y=1, pos_weight=3",
                s,
                lambda t: nn.BCEWithLogitsLoss(pos_weight=torch.tensor(3.0))(t, one),
                lambda t: 3 * F.softplus(-t),
                "logit",
            )
        )
        target_dist = torch.tensor([0.3, 0.7])
        add(
            (
                "KLDivLoss",
                "target [0.3, 0.7]",
                prob,
                # Input is LOG-probabilities, target plain probabilities.
                lambda p: nn.KLDivLoss(reduction="batchmean")(
                    torch.stack([p, 1 - p]).log().unsqueeze(0), target_dist.unsqueeze(0)
                ),
                lambda p: 0.3 * torch.log(0.3 / p) + 0.7 * torch.log(0.7 / (1 - p)),
                "predicted p(class 0)",
            )
        )
        for power in (1, 2):
            add(
                (
                    "MultiMarginLoss",
                    f"p={power}",
                    s,
                    lambda t, pw=power: nn.MultiMarginLoss(p=pw)(logits(t), torch.tensor([0])),
                    # Two wrong classes, each max(0, 1 - x_y + x_j)^p, averaged over 3 classes.
                    lambda t, pw=power: 2 * torch.clamp(1 - t, min=0) ** pw / 3,
                    x,
                )
            )
        add(
            (
                "MultiLabelMarginLoss",
                "labels {0}",
                s,
                # Target lists label indices, ended by -1.
                lambda t: nn.MultiLabelMarginLoss()(logits(t), torch.tensor([[0, -1, -1]])),
                lambda t: 2 * torch.clamp(1 - t, min=0) / 3,
                x,
            )
        )
        add(
            (
                "MultiLabelSoftMarginLoss",
                "labels [1, 0]",
                s,
                lambda t: nn.MultiLabelSoftMarginLoss()(
                    torch.stack([t, -t]).unsqueeze(0), torch.tensor([[1.0, 0.0]])
                ),
                lambda t: F.softplus(-t),
                "logit of label 0 (label 1 gets -t)",
            )
        )
        torch.manual_seed(0)
        adaptive = nn.AdaptiveLogSoftmaxWithLoss(4, 12, cutoffs=[4], div_value=2.0)
        direction = torch.randn(4)
        for target in (0, 9):
            where = "head" if target < 4 else "tail"
            add(
                (
                    "AdaptiveLogSoftmaxWithLoss",
                    f"target {target} ({where})",
                    s,
                    lambda t, c=target: (
                        adaptive((t * direction).unsqueeze(0), torch.tensor([c])).loss
                    ),
                    lambda t, c=target: -adaptive.log_prob(t.unsqueeze(1) * direction)[:, c],
                    "input = t x fixed direction",
                )
            )
    elif group == "ranking and embedding":
        for margin in (0.0, 1.0):
            add(
                (
                    "MarginRankingLoss",
                    f"margin={margin:g}",
                    s,
                    # y=1: x1 should rank higher than x2 (=0) by at least the margin.
                    lambda t, m=margin: nn.MarginRankingLoss(margin=m)(
                        t.view(1), zero.view(1), one.view(1)
                    ),
                    lambda t, m=margin: torch.clamp(m - t, min=0),
                    "x1 - x2 (y=1)",
                )
            )
        dist = torch.linspace(0, 3, 61)
        for y in (1.0, -1.0):
            add(
                (
                    "HingeEmbeddingLoss",
                    f"y={y:+g}",
                    dist,
                    lambda d, y=y: nn.HingeEmbeddingLoss()(d, torch.tensor(y)),
                    lambda d, y=y: d if y > 0 else torch.clamp(1 - d, min=0),
                    "distance",
                )
            )
        angle = torch.linspace(0, math.pi, 61)
        unit = lambda a: torch.stack([torch.cos(a), torch.sin(a)]).unsqueeze(0)  # noqa: E731
        for y, margin in ((1.0, 0.0), (-1.0, 0.0), (-1.0, 0.5)):
            add(
                (
                    "CosineEmbeddingLoss",
                    f"y={y:+g}, margin={margin:g}",
                    angle,
                    lambda a, y=y, m=margin: nn.CosineEmbeddingLoss(margin=m)(
                        unit(a), unit(zero), torch.tensor([y])
                    ),
                    lambda a, y=y, m=margin: (
                        1 - torch.cos(a) if y > 0 else torch.clamp(torch.cos(a) - m, min=0)
                    ),
                    "angle between the vectors (rad)",
                )
            )
        # Anchor at 0, positive at 1, negative at t (1-D points).
        dist = torch.linspace(0, 3, 61)
        for swap in (False, True):
            add(
                (
                    "TripletMarginLoss",
                    f"margin=1, swap={swap}",
                    dist,
                    lambda d, sw=swap: nn.TripletMarginLoss(margin=1.0, swap=sw, eps=0.0)(
                        zero.view(1, 1), one.view(1, 1), d.view(1, 1)
                    ),
                    # swap uses the smaller of d(a, n) and d(p, n) as the negative distance.
                    lambda d, sw=swap: torch.clamp(
                        1 - (torch.minimum(d, (d - 1).abs()) if sw else d) + 1, min=0
                    ),
                    "distance anchor to negative",
                )
            )
        cosine_distance = lambda a, b: 1 - F.cosine_similarity(a, b)  # noqa: E731
        positive = unit(torch.tensor(math.pi / 6))
        add(
            (
                "TripletMarginWithDistanceLoss",
                "1 - cosine, margin=0.5",
                angle,
                lambda a: nn.TripletMarginWithDistanceLoss(
                    distance_function=cosine_distance, margin=0.5
                )(unit(zero), positive, unit(a)),
                lambda a: torch.clamp(
                    (1 - math.cos(math.pi / 6)) - (1 - torch.cos(a)) + 0.5, min=0
                ),
                "angle anchor to negative (rad)",
            )
        )
    else:
        # CTC: 3 frames, classes {blank, a}; target "a". t is the logit of "a"
        # in every frame (blank stays at 0), so p = sigmoid(t) per frame.
        def ctc(t: torch.Tensor) -> torch.Tensor:
            frame = torch.stack([zero, t]).log_softmax(0)
            log_probs = frame.expand(3, 2).unsqueeze(1)
            return nn.CTCLoss(reduction="sum")(
                log_probs, torch.tensor([[1]]), torch.tensor([3]), torch.tensor([1])
            )

        def ctc_formula(t: torch.Tensor) -> torch.Tensor:
            # Paths collapsing to "a": any of the 2^3 blank/a patterns with at
            # least one "a" and no blank between two a's: aaa, aa_, _aa, a__,
            # _a_, __a (a_a would read "aa").
            p = torch.sigmoid(t)
            q = 1 - p
            return -torch.log(p**3 + 2 * p**2 * q + 3 * p * q**2)

        add(("CTCLoss", "target 'a', 3 frames", s, ctc, ctc_formula, "logit of 'a' per frame"))
    return specs


def loss_gallery(group: str = "regression") -> dict[str, Any]:
    """Evaluate each loss of one group over a sweep of its input.

    Each loss is reduced to a function of one number (an error, a logit, a
    probability, a distance, an angle) and evaluated point by point with the
    loss class. The same curve computed from the textbook formula is compared
    with it; the table lists the largest difference per curve.
    """
    # Panels keyed by loss name; several curves (targets, options) per panel.
    panels: dict[str, dict[str, list[float]]] = {}
    xs: dict[str, list[float]] = {}
    xlabels: dict[str, str] = {}
    rows = []
    for panel, label, sweep, torch_fn, formula, xlabel in _loss_specs(group):
        values, error = _curve(sweep, torch_fn, formula)
        panels.setdefault(panel, {})[label] = values
        xs[panel] = sweep.tolist()
        xlabels[panel] = xlabel
        rows.append({"loss": panel, "curve": label, "max |torch - formula|": error})
    return {"panels": panels, "x": xs, "xlabels": xlabels, "checks": rows}


if __name__ == "__main__":
    from pprint import pprint

    pprint(loss_gallery())
