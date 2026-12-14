"""Check that core/24 shows what its comments claim about losses and distances."""

from __future__ import annotations

import math

import pytest
import torch

from torch_tour.core import t24_losses as topic

ALL_LOSSES = {
    "L1Loss",
    "MSELoss",
    "CrossEntropyLoss",
    "LinearCrossEntropyLoss",
    "CTCLoss",
    "NLLLoss",
    "PoissonNLLLoss",
    "GaussianNLLLoss",
    "KLDivLoss",
    "BCELoss",
    "BCEWithLogitsLoss",
    "MarginRankingLoss",
    "HingeEmbeddingLoss",
    "MultiLabelMarginLoss",
    "HuberLoss",
    "SmoothL1Loss",
    "SoftMarginLoss",
    "MultiLabelSoftMarginLoss",
    "CosineEmbeddingLoss",
    "MultiMarginLoss",
    "TripletMarginLoss",
    "TripletMarginWithDistanceLoss",
    "AdaptiveLogSoftmaxWithLoss",
}


def test_gallery_covers_all_23_losses_and_matches_formulas():
    seen = set()
    for group in topic.GROUPS:
        out = topic.loss_gallery(group)
        seen |= set(out["panels"])
        for row in out["checks"]:
            assert row["max |torch - formula|"] < 1e-4, row
        for panel, curves in out["panels"].items():
            for values in curves.values():
                assert len(values) == len(out["x"][panel])
    assert seen == ALL_LOSSES
    assert len(ALL_LOSSES) == 23


def test_reductions_and_what_mean_divides_by():
    facts = topic.reductions()
    assert facts["'mean' == none.mean()"] and facts["'sum' == none.sum()"]
    assert facts["CE 'mean' == sum / total weight of counted targets"] is True
    assert facts["CE 'mean' == plain average (it is not)"] is False
    assert facts["CE per-sample, last target ignored"][-1] == 0.0
    assert facts["KL 'batchmean' == mean of per-row KL"] is True
    assert facts["KL 'mean' == per-row KL / number of classes"] is True
    # The weighted functional losses disagree about the weighted mean (as installed).
    assert facts["F.mse_loss(weight=w) == sum(w * err²) / sum(w)"] is True
    assert facts["F.l1_loss(weight=w) == sum(w * |err|) / sum(w)"] is True
    assert facts["F.huber_loss(weight=w) == mean(w * huber)"] is True


@pytest.mark.parametrize("smoothing", [0.0, 0.1, 0.4])
def test_cross_entropy_identities(smoothing):
    facts = topic.cross_entropy_options(label_smoothing=smoothing)
    assert facts["CrossEntropyLoss == NLLLoss(LogSoftmax(x))"] is True
    assert facts["== mean of -log softmax at the target"] is True
    assert facts["d loss / d logits == (softmax - one_hot) / N"] is True
    assert facts["== CE against smoothed probability targets"] is True
    assert facts["per-pixel CE: logits (N, C, H, W), target (N, H, W) -> loss shape"] == (2, 3, 3)
    floor = facts["lowest CE reachable from softmaxed inputs (4 classes)"]
    assert floor == pytest.approx(math.log(math.e + 3) - 1, abs=1e-4)


def test_bce_split_saturates_and_fused_stays_exact():
    out = topic.bce_stability(limit=30.0, steps=61)
    facts = out["facts"]
    assert 15 < facts["smallest logit where float32 sigmoid == 1.0"] < 18
    assert facts["BCELoss value there (clamped log)"] == 100.0
    assert facts["its gradient there"] == 0.0
    assert facts["BCEWithLogitsLoss at the largest logit"] == pytest.approx(30.0)
    assert max(out["gradient"]["BCEWithLogitsLoss"]) == pytest.approx(1.0)


def test_robust_losses_resist_outliers():
    out = topic.robust_regression(outliers=0.15)
    params = out["parameters (true slope 2, intercept 1)"]
    assert abs(params["L1Loss"]["intercept"] - 1) < 0.5
    assert abs(params["MSELoss"]["intercept"] - 1) > 1.5
    huber, smooth = params["HuberLoss(delta=1)"], params["SmoothL1Loss(beta=1)"]
    assert huber == pytest.approx(smooth, abs=0.02)
    assert out["HuberLoss(delta) == delta * SmoothL1Loss(beta=delta)"] is True
    clean = topic.robust_regression(outliers=0.0)["parameters (true slope 2, intercept 1)"]
    assert abs(clean["MSELoss"]["slope"] - 2) < 0.2


@pytest.mark.parametrize(("frames", "target"), [(5, "ab"), (4, "aa"), (3, "a"), (6, "abb")])
def test_ctc_equals_brute_force(frames, target):
    facts = topic.ctc_example(frames=frames, target=target)["facts"]
    assert facts["CTCLoss(reduction='sum')"] == pytest.approx(
        facts["-log(sum of their probabilities)"], abs=1e-4
    )
    assert facts["CTCLoss(reduction='mean')"] == pytest.approx(
        facts["sum / target length"], abs=1e-4
    )
    assert facts["paths in total"] == 3**frames
    assert facts["target of 8 repeated a's in 5 frames"] == math.inf
    assert facts["... with zero_infinity=True"] == 0.0


def test_ctc_impossible_target():
    facts = topic.ctc_example(frames=2, target="aa")["facts"]
    assert facts["paths that collapse to the target"] == 0
    assert facts["CTCLoss(reduction='sum')"] == math.inf


def test_linear_cross_entropy_matches_reference():
    out = topic.linear_cross_entropy(batch=64, num_classes=512, batch_chunk_size=16)
    for key in (
        "loss (reference) == Linear + CrossEntropyLoss",
        "loss (chunked) == reference",
        "input gradients equal",
        "weight gradients equal",
        "F.linear_cross_entropy == module",
    ):
        assert out[key] is True, key
    assert out["parameters"] == {"linear.weight": (512, 32)}
    assert out["second backward on the chunked path"].startswith("RuntimeError")
    assert out["full logits tensor, MiB"] == 4 * out["one chunk of logits, MiB"]


def test_adaptive_log_softmax():
    out = topic.adaptive_log_softmax(n_classes=500, cutoff_1=20, cutoff_2=100)
    assert out["output = log-prob of each target"] and out["loss == -mean(output)"]
    assert out["log_prob sums to 1 over all classes"] and out["predict == log_prob.argmax"]
    assert out["head size (shortlist + clusters)"] == 20 + 2
    assert out["parameters"] < out["parameters of a full Linear(in, n_classes)"]


@pytest.mark.parametrize("p", [1.0, 2.0, 3.0])
def test_distances(p):
    out = topic.distances(p=p)
    assert all(v is True for v in out["facts"].values() if isinstance(v, bool))
    assert torch.allclose(out["similarity matrix"].diagonal(), torch.ones(6))
    assert out["facts"]["pdist length = n(n-1)/2"] == (15, 15)


def test_every_functional_form_equals_its_module():
    rows = topic.functional_forms()
    assert all(row["equal"] for row in rows)
    assert len(rows) == 22
