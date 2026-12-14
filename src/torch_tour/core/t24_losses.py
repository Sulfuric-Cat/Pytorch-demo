"""core/24 · Loss and distance functions.

The loss is the only place where a model is told what "good" means, and each
loss encodes a different opinion: how hard to punish large errors, what to do
with outliers, whether a near miss counts, how confident to be. This topic draws
every loss PyTorch ships as a curve over its input, checks each against its
formula, and then looks at the options and numerical traps that matter in
practice (reductions, class weights, label smoothing, logits versus
probabilities, outliers, CTC alignments, memory of large output layers).

Docs: https://docs.pytorch.org/docs/2.15/nn.html#loss-functions
      https://docs.pytorch.org/docs/2.15/nn.html#distance-functions
      https://docs.pytorch.org/docs/2.15/nn.functional.html#loss-functions
      https://docs.pytorch.org/docs/2.15/nn.functional.html#distance-functions
"""

from __future__ import annotations

import contextlib
import itertools
import math
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/24",
    title="Loss and distance functions",
    summary=(
        "All 23 loss classes drawn as curves and checked against their formulas, "
        "reductions, CrossEntropyLoss options, logits versus probabilities, "
        "robust losses on data with outliers, CTC by brute force, the new "
        "LinearCrossEntropyLoss, AdaptiveLogSoftmaxWithLoss and the distance functions."
    ),
    apis=(
        Api("torch.nn.L1Loss"),
        Api("torch.nn.MSELoss"),
        Api("torch.nn.CrossEntropyLoss"),
        Api("torch.nn.LinearCrossEntropyLoss"),
        Api("torch.nn.LinearCrossEntropyOptions"),
        Api("torch.nn.CTCLoss"),
        Api("torch.nn.NLLLoss"),
        Api("torch.nn.PoissonNLLLoss"),
        Api("torch.nn.GaussianNLLLoss"),
        Api("torch.nn.KLDivLoss"),
        Api("torch.nn.BCELoss"),
        Api("torch.nn.BCEWithLogitsLoss"),
        Api("torch.nn.MarginRankingLoss"),
        Api("torch.nn.HingeEmbeddingLoss"),
        Api("torch.nn.MultiLabelMarginLoss"),
        Api("torch.nn.HuberLoss"),
        Api("torch.nn.SmoothL1Loss"),
        Api("torch.nn.SoftMarginLoss"),
        Api("torch.nn.MultiLabelSoftMarginLoss"),
        Api("torch.nn.CosineEmbeddingLoss"),
        Api("torch.nn.MultiMarginLoss"),
        Api("torch.nn.TripletMarginLoss"),
        Api("torch.nn.TripletMarginWithDistanceLoss"),
        Api("torch.nn.AdaptiveLogSoftmaxWithLoss"),
        Api("torch.nn.CosineSimilarity"),
        Api("torch.nn.PairwiseDistance"),
        Api("torch.nn.functional.binary_cross_entropy"),
        Api("torch.nn.functional.binary_cross_entropy_with_logits"),
        Api("torch.nn.functional.poisson_nll_loss"),
        Api("torch.nn.functional.cosine_embedding_loss"),
        Api("torch.nn.functional.cross_entropy"),
        Api("torch.nn.functional.ctc_loss"),
        Api("torch.nn.functional.gaussian_nll_loss"),
        Api("torch.nn.functional.hinge_embedding_loss"),
        Api("torch.nn.functional.kl_div"),
        Api("torch.nn.functional.l1_loss"),
        Api("torch.nn.functional.linear_cross_entropy"),
        Api("torch.nn.functional.mse_loss"),
        Api("torch.nn.functional.margin_ranking_loss"),
        Api("torch.nn.functional.multilabel_margin_loss"),
        Api("torch.nn.functional.multilabel_soft_margin_loss"),
        Api("torch.nn.functional.multi_margin_loss"),
        Api("torch.nn.functional.nll_loss"),
        Api("torch.nn.functional.huber_loss"),
        Api("torch.nn.functional.smooth_l1_loss"),
        Api("torch.nn.functional.soft_margin_loss"),
        Api("torch.nn.functional.triplet_margin_loss"),
        Api("torch.nn.functional.triplet_margin_with_distance_loss"),
        Api("torch.nn.functional.cosine_similarity"),
        Api("torch.nn.functional.pairwise_distance"),
        Api("torch.nn.functional.pdist"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/nn.html#loss-functions",
        "https://docs.pytorch.org/docs/2.15/nn.functional.html#loss-functions",
        "https://docs.pytorch.org/docs/2.15/generated/torch.nn.LinearCrossEntropyLoss.html",
        "https://docs.pytorch.org/docs/2.15/generated/torch.nn.CTCLoss.html",
    ),
)


GROUPS = ("regression", "classification", "ranking and embedding", "sequence")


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


@demo("Every loss as a curve, checked against its formula")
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


@demo("reduction='none' | 'mean' | 'sum', and what 'mean' divides by")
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


@demo("CrossEntropyLoss: options, soft targets and its gradient")
def cross_entropy_options(label_smoothing: float = 0.1, seed: int = 0) -> dict[str, Any]:
    """Cross entropy takes raw logits and combines LogSoftmax with NLLLoss.

    Passing probabilities (after a softmax) instead of logits is a silent bug:
    the loss still trains, but on squashed inputs. Targets can be class
    indices or full probability distributions (soft labels, mixup), and the
    class axis is always dim 1, also for per-pixel or per-token losses.
    """
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(6, 4, generator=g, requires_grad=True)
    labels = torch.randint(0, 4, (6,), generator=g)
    ce = nn.CrossEntropyLoss()(logits, labels)
    via_nll = nn.NLLLoss()(nn.LogSoftmax(dim=1)(logits), labels)
    by_hand = -logits.log_softmax(1)[torch.arange(6), labels].mean()
    (grad,) = torch.autograd.grad(ce, logits)
    one_hot = F.one_hot(labels, 4).float()
    smooth = nn.CrossEntropyLoss(label_smoothing=label_smoothing)(logits, labels)
    # Label smoothing == cross entropy against (1-e) * one-hot + e / C.
    soft_equivalent = F.cross_entropy(logits, (1 - label_smoothing) * one_hot + label_smoothing / 4)
    soft_targets = torch.randn(6, 4, generator=g).softmax(1)
    seg_logits = torch.randn(2, 4, 3, 3, generator=g)  # (batch, classes, H, W)
    seg_labels = torch.randint(0, 4, (2, 3, 3), generator=g)
    return {
        "CrossEntropyLoss == NLLLoss(LogSoftmax(x))": bool(torch.isclose(ce, via_nll)),
        "== mean of -log softmax at the target": bool(torch.isclose(ce, by_hand)),
        # The gradient is (softmax - one-hot) / batch: errors pushed back as probabilities.
        "d loss / d logits == (softmax - one_hot) / N": bool(
            torch.allclose(grad, (logits.softmax(1) - one_hot) / 6, atol=1e-6)
        ),
        f"label_smoothing={label_smoothing}": round(float(smooth.detach()), 4),
        "== CE against smoothed probability targets": bool(
            torch.isclose(smooth, soft_equivalent, atol=1e-6)
        ),
        "probability targets accepted (soft labels)": round(
            float(F.cross_entropy(logits.detach(), soft_targets)), 4
        ),
        "per-pixel CE: logits (N, C, H, W), target (N, H, W) -> loss shape": tuple(
            F.cross_entropy(seg_logits, seg_labels, reduction="none").shape
        ),
        "mistake: softmax first, then CE": round(
            float(F.cross_entropy(logits.softmax(1), labels).detach()), 4
        ),
        "correct CE on logits": round(float(ce.detach()), 4),
        # CE applies its own softmax. The most confident softmaxed input,
        # [1, 0, 0, 0], becomes probabilities e/(e+3), so the loss can never get
        # below log(e + 3) - 1, and its gradients stay small: training stalls.
        "lowest CE reachable from softmaxed inputs (4 classes)": round(
            float(F.cross_entropy(torch.tensor([[1.0, 0, 0, 0]]), torch.tensor([0]))), 4
        ),
    }


@demo("BCEWithLogitsLoss versus Sigmoid + BCELoss at large logits")
def bce_stability(limit: float = 30.0, steps: int = 61) -> dict[str, Any]:
    """The same loss, computed two ways in float32, for target 0.

    Sigmoid rounds to exactly 1.0 for logits above about 17 in float32, so
    log(1 - p) becomes log(0). BCELoss clamps the log at -100, giving a flat
    loss of 100 with zero gradient: the model is told it is very wrong but not
    in which direction. BCEWithLogitsLoss uses the log-sum-exp form and stays
    exact (loss = logit) with gradient 1.
    """
    logits = torch.linspace(-limit, limit, steps, requires_grad=True)
    # Target 0 is the side that breaks: large positive logits make 1 - p round to 0.
    target = torch.zeros(steps)
    fused = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    (grad_fused,) = torch.autograd.grad(fused.sum(), logits)
    split = F.binary_cross_entropy(torch.sigmoid(logits), target, reduction="none")
    (grad_split,) = torch.autograd.grad(split.sum(), logits)
    fused, split = fused.detach(), split.detach()
    saturated = torch.sigmoid(logits.detach()) == 1.0
    return {
        "x": logits.detach().tolist(),
        "loss": {
            "BCEWithLogitsLoss": fused.detach().tolist(),
            "Sigmoid + BCELoss": split.detach().tolist(),
        },
        "gradient": {
            "BCEWithLogitsLoss": grad_fused.tolist(),
            "Sigmoid + BCELoss": grad_split.tolist(),
        },
        "facts": {
            "smallest logit where float32 sigmoid == 1.0": float(logits.detach()[saturated].min())
            if saturated.any()
            else "none in range",
            "BCELoss value there (clamped log)": float(split[saturated][0])
            if saturated.any()
            else "-",
            "its gradient there": float(grad_split[saturated][0]) if saturated.any() else "-",
            "BCEWithLogitsLoss at the largest logit": round(float(fused[-1]), 4),
        },
    }


def _line_data(
    n: int, outliers: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """y = 2x + 1 with small noise, and a fraction of points pushed far up."""
    g = torch.Generator().manual_seed(seed)
    x = torch.linspace(-2, 2, n)
    y = 2 * x + 1 + 0.3 * torch.randn(n, generator=g)
    bad = torch.rand(n, generator=g) < outliers
    y = torch.where(bad, y + 12 + 3 * torch.rand(n, generator=g), y)
    return x, y, bad


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """Run tiny optimizations on one intra-op thread, then restore the setting."""
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(saved)


@demo("Robust regression: fitting a line through outliers")
def robust_regression(outliers: float = 0.15, delta: float = 1.0, seed: int = 0) -> dict[str, Any]:
    """Fit y = a x + b with four losses on data where some points are far off.

    MSE grows quadratically, so a few outliers dominate the total and drag
    the line towards them (it estimates the mean). L1 grows linearly and
    estimates the median, so it barely moves. Huber and SmoothL1 are quadratic
    near zero (smooth, well-behaved gradients) and linear beyond `delta`.
    HuberLoss(delta) equals delta x SmoothL1Loss(beta=delta), so the two have
    the same minimum and give the same line.
    """
    x, y, bad = _line_data(80, outliers, seed)
    losses = {
        "MSELoss": nn.MSELoss(),
        "L1Loss": nn.L1Loss(),
        f"HuberLoss(delta={delta:g})": nn.HuberLoss(delta=delta),
        f"SmoothL1Loss(beta={delta:g})": nn.SmoothL1Loss(beta=delta),
    }
    fits, params = {}, {}
    grid = torch.linspace(-2, 2, 50)
    # One (slope, intercept) row per loss, optimized together: the losses touch
    # disjoint rows, so summing them optimizes each line independently.
    w = torch.zeros(len(losses), 2, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=0.1)
    with single_thread():
        for _ in range(300):
            optimizer.zero_grad()
            total = sum(
                loss_fn(w[i, 0] * x + w[i, 1], y) for i, loss_fn in enumerate(losses.values())
            )
            total.backward()
            optimizer.step()
    for i, name in enumerate(losses):
        slope, intercept = (float(v) for v in w[i].detach())
        fits[name] = (slope * grid + intercept).tolist()
        params[name] = {"slope": round(slope, 3), "intercept": round(intercept, 3)}
    return {
        "x": x,
        "y": y,
        "outliers": bad.float(),
        "grid": grid.tolist(),
        "fits": fits,
        "parameters (true slope 2, intercept 1)": params,
        "number of outliers": int(bad.sum()),
        "HuberLoss(delta) == delta * SmoothL1Loss(beta=delta)": bool(
            torch.isclose(
                F.huber_loss(x, y, delta=delta), delta * F.smooth_l1_loss(x, y, beta=delta)
            )
        ),
    }


@demo("CTC: summing over every alignment by brute force")
def ctc_example(frames: int = 5, target: str = "ab", seed: int = 0) -> dict[str, Any]:
    """CTCLoss is -log of the total probability of all frame-level paths
    that collapse to the target.

    A path assigns one symbol (or the blank "_") to each frame; collapsing
    merges repeats and then drops blanks ("aa_b" -> "ab"). With an alphabet of
    3 and a handful of frames every path can be listed, so the loss can be
    checked by brute force.
    """
    alphabet = "_ab"  # index 0 is the blank, as CTCLoss expects by default
    g = torch.Generator().manual_seed(seed)
    log_probs = torch.randn(frames, 1, len(alphabet), generator=g).log_softmax(2)
    labels = torch.tensor([[alphabet.index(c) for c in target]])
    loss_sum = nn.CTCLoss(reduction="sum")(
        log_probs, labels, torch.tensor([frames]), torch.tensor([len(target)])
    )

    def collapse(path: tuple[int, ...]) -> str:
        merged = [s for i, s in enumerate(path) if i == 0 or s != path[i - 1]]
        return "".join(alphabet[s] for s in merged if s != 0)

    probs = log_probs[:, 0].exp()
    matching = []
    total = 0.0
    for path in itertools.product(range(len(alphabet)), repeat=frames):
        p = float(torch.prod(probs[torch.arange(frames), torch.tensor(path)]))
        if collapse(path) == target:
            total += p
            matching.append({"path": "".join(alphabet[s] for s in path), "probability": p})
    matching.sort(key=lambda r: -r["probability"])
    greedy = tuple(int(i) for i in probs.argmax(1))
    # A target that needs more frames than exist has probability 0: loss inf.
    too_long = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1]])
    lengths = (torch.tensor([frames]), torch.tensor([8]))
    infinite = F.ctc_loss(log_probs, too_long, *lengths, reduction="sum")
    zeroed = F.ctc_loss(log_probs, too_long, *lengths, reduction="sum", zero_infinity=True)
    return {
        "per-frame probabilities (frame x [_, a, b])": probs,
        "paths": matching[:12],
        "facts": {
            "paths in total": len(alphabet) ** frames,
            "paths that collapse to the target": len(matching),
            # No path at all (target too long for the frames) means probability 0.
            "-log(sum of their probabilities)": round(-math.log(total), 5)
            if total > 0
            else math.inf,
            "CTCLoss(reduction='sum')": round(float(loss_sum), 5),
            # The default 'mean' divides each loss by its target length first.
            "CTCLoss(reduction='mean')": round(
                float(
                    F.ctc_loss(
                        log_probs, labels, torch.tensor([frames]), torch.tensor([len(target)])
                    )
                ),
                5,
            ),
            "sum / target length": round(float(loss_sum) / len(target), 5),
            "greedy decoding (argmax per frame, collapsed)": collapse(greedy),
            "target of 8 repeated a's in 5 frames": float(infinite),
            "... with zero_infinity=True": float(zeroed),
        },
    }


@demo("LinearCrossEntropyLoss: the output layer and the loss in one, without the logits")
def linear_cross_entropy(
    batch: int = 256,
    in_features: int = 32,
    num_classes: int = 4096,
    batch_chunk_size: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """Linear layer + cross entropy, optionally computed chunk by chunk.

    New in 2.13. The usual `CrossEntropyLoss(linear(h), target)` materializes
    a (batch, num_classes) logits tensor, plus its gradient in the backward
    pass. For a language-model head (num_classes = vocabulary of 100k+), that
    tensor is often the largest in the whole step. With `options=
    LinearCrossEntropyOptions(...)` the loss walks the batch in chunks and
    never holds all logits at once; with `options=None` it is the reference
    Linear + CrossEntropyLoss.
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    h = torch.randn(batch, in_features, generator=g, requires_grad=True)
    target = torch.randint(0, num_classes, (batch,), generator=g)
    reference = nn.LinearCrossEntropyLoss(in_features, num_classes)
    options = nn.LinearCrossEntropyOptions(batch_chunk_size=batch_chunk_size)
    chunked = nn.LinearCrossEntropyLoss(in_features, num_classes, options=options)
    chunked.load_state_dict(reference.state_dict())
    weight = reference.linear.weight

    # The chunked kernels run many small matrix products; on a busy CPU the
    # thread pool made them seconds slower, one thread keeps them fast.
    with single_thread():
        loss_ref = reference(h, target)
        grad_h_ref, grad_w_ref = torch.autograd.grad(loss_ref, (h, weight))
        loss_chunked = chunked(h, target)
        grad_h, grad_w = torch.autograd.grad(loss_chunked, (h, chunked.linear.weight))
        classic = F.cross_entropy(h @ weight.T, target)

        # The default chunked backward consumes its saved gradients, so a second
        # backward through the same graph fails unless allow_retain_graph=True.
        second = chunked(h, target)
        second.backward(retain_graph=True)
        try:
            second.backward()
            second_backward = "allowed"
        except RuntimeError as err:
            second_backward = f"RuntimeError: {str(err).splitlines()[0][:90]}"
        h.grad = None

    def mib(elements: int) -> float:
        return round(elements * 4 / 2**20, 2)

    return {
        "parameters": {n: tuple(p.shape) for n, p in reference.named_parameters()},
        "loss (reference) == Linear + CrossEntropyLoss": bool(torch.isclose(loss_ref, classic)),
        "loss (chunked) == reference": bool(torch.isclose(loss_chunked, loss_ref, atol=1e-5)),
        "input gradients equal": bool(torch.allclose(grad_h, grad_h_ref, atol=1e-6)),
        "weight gradients equal": bool(torch.allclose(grad_w, grad_w_ref, atol=1e-6)),
        "F.linear_cross_entropy == module": bool(
            torch.isclose(F.linear_cross_entropy(h, weight, target), loss_ref)
        ),
        # float32 sizes of the tensors the reference path builds and the chunked one avoids.
        "full logits tensor, MiB": mib(batch * num_classes),
        "one chunk of logits, MiB": mib(min(batch_chunk_size, batch) * num_classes),
        "the input h itself, MiB": mib(batch * in_features),
        "second backward on the chunked path": second_backward,
    }


@demo("AdaptiveLogSoftmaxWithLoss: cheap softmax for skewed vocabularies")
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


@demo("Distance functions: cosine similarity, pairwise distance, pdist")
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


@demo("Functional forms: every loss class is a thin wrapper")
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
