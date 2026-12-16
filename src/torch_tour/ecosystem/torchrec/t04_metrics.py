"""torchrec/04 · Metrics.

A recommender is judged on streams: millions of predictions per hour, with
click rates that drift. torchrec.metrics keeps running sums (states) per
metric and per task, reports each metric twice (over a sliding window of
recent examples and over the whole lifetime), and in distributed training
reduces the states across ranks before computing. This topic feeds a stream
of batches through RecMetricModule, checks every number against its direct
formula, and plots window against lifetime as the stream drifts.

Docs: https://github.com/meta-pytorch/torchrec/tree/v1.10.0/torchrec/metrics
      https://meta-pytorch.org/torchrec/
"""

from __future__ import annotations

import math
from typing import Any

import torch

from torch_tour.ecosystem.torchrec.t01_sparse import import_torchrec
from torch_tour.registry import Api, Topic, demo

metric_module = import_torchrec("torchrec.metrics.metric_module")
metrics_config = import_torchrec("torchrec.metrics.metrics_config")
rec_metric = import_torchrec("torchrec.metrics.rec_metric")
throughput = import_torchrec("torchrec.metrics.throughput")

_SRC = "https://github.com/meta-pytorch/torchrec/blob/v1.10.0/torchrec/metrics/"


def gallery() -> dict[str, str]:
    """Metric module file -> class, for every metric the gallery runs.

    Each class lives in torchrec.metrics.<file>. Left out: metrics that need
    inputs beyond predictions, labels and weights (GAUC, segmented NE, session
    metrics, multiclass recall, tensor-weighted average, output, tower QPS)
    and HindsightTargetPR, whose window curve held uninitialised values here.
    """
    return {
        "ne": "NEMetric",
        "auc": "AUCMetric",
        "calibration": "CalibrationMetric",
        "ctr": "CTRMetric",
        "accuracy": "AccuracyMetric",
        "precision": "PrecisionMetric",
        "recall": "RecallMetric",
        "mse": "MSEMetric",
        "mae": "MAEMetric",
        "nmse": "NMSEMetric",
        "auprc": "AUPRCMetric",
        "rauc": "RAUCMetric",
        "xauc": "XAUCMetric",
        "ne_positive": "NEPositiveMetric",
        "unweighted_ne": "UnweightedNEMetric",
        "cali_free_ne": "CaliFreeNEMetric",
        "ne_with_recalibration": "RecalibratedNEMetric",
        "calibration_with_recalibration": "RecalibratedCalibrationMetric",
        "serving_ne": "ServingNEMetric",
        "serving_calibration": "ServingCalibrationMetric",
        "weighted_avg": "WeightedAvgMetric",
        "average": "AverageMetric",
        "weighted_sum_predictions": "WeightedSumPredictionsMetric",
        "num_positive_samples": "NumPositiveSamplesMetric",
        "sum_weights": "SumWeightsMetric",
        "num_missing_labels": "NumMissingLabelsMetric",
        "scalar": "ScalarMetric",
    }


GALLERY = gallery()


def _metric_api(file: str, cls: str) -> Api:
    return Api(f"torchrec.metrics.{file}.{cls}", url=f"{_SRC}{file}.py")


TOPIC = Topic(
    id="torchrec/04",
    title="Metrics",
    summary=(
        "RecMetricModule built from a MetricsConfig or from metric classes, windowed versus "
        "lifetime values on a drifting stream, a gallery of the metrics that run on plain "
        "predictions and labels (each checked against its formula), NDCG over sessions, and "
        "several weighted tasks at once."
    ),
    requires=("lib:torchrec",),
    apis=(
        Api(
            "torchrec.metrics.metric_module.RecMetricModule",
            url=f"{_SRC}metric_module.py",
        ),
        Api(
            "torchrec.metrics.metric_module.generate_metric_module",
            url=f"{_SRC}metric_module.py",
        ),
        Api("torchrec.metrics.metrics_config.MetricsConfig", url=f"{_SRC}metrics_config.py"),
        Api("torchrec.metrics.metrics_config.RecMetricDef", url=f"{_SRC}metrics_config.py"),
        Api("torchrec.metrics.metrics_config.RecMetricEnum", url=f"{_SRC}metrics_config.py"),
        Api("torchrec.metrics.metrics_config.RecTaskInfo", url=f"{_SRC}metrics_config.py"),
        Api("torchrec.metrics.metrics_config.RecComputeMode", url=f"{_SRC}metrics_config.py"),
        Api("torchrec.metrics.metrics_config.ThroughputDef", url=f"{_SRC}metrics_config.py"),
        Api("torchrec.metrics.rec_metric.RecMetricList", url=f"{_SRC}rec_metric.py"),
        Api("torchrec.metrics.rec_metric.RecMetric", url=f"{_SRC}rec_metric.py"),
        Api("torchrec.metrics.throughput.ThroughputMetric", url=f"{_SRC}throughput.py"),
        _metric_api("ndcg", "NDCGMetric"),
        *(_metric_api(file, cls) for file, cls in GALLERY.items()),
    ),
    docs=(
        "https://github.com/meta-pytorch/torchrec/tree/v1.10.0/torchrec/metrics",
        "https://research.facebook.com/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/",
    ),
)


# ---------------------------------------------------------------------------
# Direct formulas, the references every metric is checked against
# ---------------------------------------------------------------------------


def _entropy(rate: float) -> float:
    return -(rate * math.log(rate) + (1 - rate) * math.log(1 - rate))


def normalized_entropy(p: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None) -> float:
    """Log loss divided by the log loss of always predicting the average click rate.

    NE = 1 means "no better than knowing the base rate"; lower is better. The
    normalisation makes days with different click rates comparable.
    """
    w = torch.ones_like(p) if w is None else w
    p = p.double().clamp(1e-7, 1 - 1e-7)
    cross_entropy = -(w * (y * p.log() + (1 - y) * (1 - p).log())).sum() / w.sum()
    return float(cross_entropy / _entropy(float((w * y).sum() / w.sum())))


def rank_auc(p: torch.Tensor, y: torch.Tensor) -> float:
    """Unweighted AUC from ranks: the chance a click outscores a non-click."""
    order = p.argsort()
    ranks = torch.empty(len(p), dtype=torch.float64)
    ranks[order] = torch.arange(1, len(p) + 1, dtype=torch.float64)
    pos = y.bool()
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _stream(
    batches: int, batch_size: int, drift_at: int, drift: float, seed: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Predictions from a model that was right until the world changed.

    Up to batch `drift_at` the labels are drawn from the predicted
    probabilities, so the model is calibrated. After it the true odds of a
    click are multiplied by `drift` while the model keeps predicting the same:
    it now under-predicts.
    """
    g = torch.Generator().manual_seed(seed)
    out = []
    for b in range(batches):
        # Mostly low click probabilities, as in real traffic.
        p = 0.01 + 0.8 * torch.rand(batch_size, generator=g) ** 2
        odds = p / (1 - p) * (drift if b >= drift_at else 1.0)
        truth = odds / (1 + odds)
        y = (torch.rand(batch_size, generator=g) < truth).float()
        out.append((p, y))
    return out


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------

STREAM_METRICS = ("NE", "AUC", "CALIBRATION", "CTR", "ACCURACY", "MSE")


@demo(
    "RecMetricModule on a drifting stream: window vs lifetime",
    fast={"batches": 12, "drift_at": 6},
)
def metric_stream(
    batches: int = 40,
    batch_size: int = 100,
    window_size: int = 500,
    drift_at: int = 20,
    drift: float = 3.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Update a RecMetricModule batch by batch and compute after every batch.

    The window value covers the last `window_size` examples and reacts to the
    drift within a few batches; the lifetime value averages over everything
    seen and moves slowly. Monitoring dashboards show both for that reason.
    AUC is only reported over the window (it is not a sum of per-batch parts).
    """
    task = metrics_config.RecTaskInfo(
        name="click", label_name="label", prediction_name="prediction", weight_name="weight"
    )
    config = metrics_config.MetricsConfig(
        rec_tasks=[task],
        rec_metrics={
            metrics_config.RecMetricEnum[name]: metrics_config.RecMetricDef(
                rec_task_indices=[0], window_size=window_size
            )
            for name in STREAM_METRICS
        },
        throughput_metric=metrics_config.ThroughputDef(),
        state_metrics=[],
        # compute() is expensive in production, so the module suggests when
        # to call it; here every 5 batches.
        compute_interval_steps=5,
    )
    module = metric_module.generate_metric_module(
        metric_module.RecMetricModule,
        metrics_config=config,
        batch_size=batch_size,
        world_size=1,
        my_rank=0,
        state_metrics_mapping={},
        device=torch.device("cpu"),
    )
    stream = _stream(batches, batch_size, drift_at, drift, seed)
    series: dict[str, list[float]] = {}
    should = []
    for p, y in stream:
        module.update({"prediction": p, "label": y, "weight": torch.ones_like(p)})
        should.append(module.should_compute())
        # compute() returns DeferrableMetrics (a mapping that may wrap a Future
        # when metrics are computed off the training thread); resolve() waits.
        values = module.compute().resolve()
        for key, value in values.items():
            if "|" in key and "throughput" not in key:
                series.setdefault(key.split("|", 1)[1], []).append(float(value.flatten()[0]))

    all_p = torch.cat([p for p, _ in stream])
    all_y = torch.cat([y for _, y in stream])
    last_p, last_y = all_p[-window_size:], all_y[-window_size:]
    checks = {
        "lifetime_ne == formula": math.isclose(
            series["lifetime_ne"][-1], normalized_entropy(all_p, all_y), rel_tol=1e-4
        ),
        "window_ne == formula on the last window_size examples": math.isclose(
            series["window_ne"][-1], normalized_entropy(last_p, last_y), rel_tol=1e-4
        ),
        "window_auc == rank formula": math.isclose(
            series["window_auc"][-1], rank_auc(last_p, last_y), abs_tol=1e-4
        ),
        "lifetime_calibration == sum(p) / sum(y)": math.isclose(
            series["lifetime_calibration"][-1], float(all_p.sum() / all_y.sum()), rel_tol=1e-5
        ),
        "window_ctr == mean(y) over the window": math.isclose(
            series["window_ctr"][-1], float(last_y.mean()), rel_tol=1e-6
        ),
        "lifetime_mse == mean((p - y)^2)": math.isclose(
            series["lifetime_mse"][-1], float(((all_p - all_y) ** 2).mean()), rel_tol=1e-5
        ),
        "lifetime_accuracy == mean((p >= 0.5) == y)": math.isclose(
            series["lifetime_accuracy"][-1],
            float(((all_p >= 0.5).float() == all_y).float().mean()),
            rel_tol=1e-6,
        ),
    }
    return {
        "series": series,
        "drift_at": drift_at,
        "facts": {
            **checks,
            "metric keys (last compute)": sorted(series),
            "should_compute() true at batches": [i + 1 for i, s in enumerate(should) if s],
            "window in batches": window_size // batch_size,
        },
    }


@demo("Gallery: every metric that runs on predictions and labels")
def metric_gallery(samples: int = 2000, weighted: bool = False, seed: int = 0) -> dict[str, Any]:
    """Build a RecMetricModule from metric classes and compare with direct formulas.

    Every metric class takes the same arguments (world size, rank, batch
    size, tasks, window) and goes into a RecMetricList. Weights scale each
    example's contribution, for example to undo down-sampling of negatives.
    """
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(samples, generator=g).clamp(1e-3, 1 - 1e-3)
    y = (torch.rand(samples, generator=g) < p).float()
    w = torch.rand(samples, generator=g) * 2 if weighted else torch.ones(samples)
    task = metrics_config.RecTaskInfo(name="click")
    metric_list = []
    for file, cls in GALLERY.items():
        metric_cls = getattr(import_torchrec(f"torchrec.metrics.{file}"), cls)
        metric_list.append(
            metric_cls(
                world_size=1, my_rank=0, batch_size=samples, tasks=[task], window_size=samples
            )
        )
    assert all(isinstance(m, rec_metric.RecMetric) for m in metric_list)
    module = metric_module.RecMetricModule(
        batch_size=samples,
        world_size=1,
        rec_tasks=[task],
        rec_metrics=rec_metric.RecMetricList(metric_list),
        throughput_metric=throughput.ThroughputMetric(
            batch_size=samples, world_size=1, window_seconds=100
        ),
    )
    module.update({"prediction": p, "label": y, "weight": w})
    values = {k: float(v.flatten()[0]) for k, v in module.compute().resolve().items()}

    ws = w.sum()
    pred = (p >= 0.5).float()
    tp = (w * pred * y).sum()
    expected = {
        "ne-click|lifetime_ne": normalized_entropy(p, y, w),
        "unweighted_ne-click|lifetime_unweighted_ne": normalized_entropy(p, y),
        # The AUC formula here is unweighted, so it is only compared without weights.
        "auc-click|window_auc": rank_auc(p, y) if not weighted else None,
        "calibration-click|lifetime_calibration": float((w * p).sum() / (w * y).sum()),
        "ctr-click|lifetime_ctr": float((w * y).sum() / ws),
        "accuracy-click|lifetime_accuracy": float((w * (pred == y)).sum() / ws),
        "precision-click|lifetime_precision": float(tp / (w * pred).sum()),
        "recall-click|lifetime_recall": float(tp / (w * y).sum()),
        "mse-click|lifetime_mse": float((w * (p - y) ** 2).sum() / ws),
        "mse-click|lifetime_rmse": float(((w * (p - y) ** 2).sum() / ws).sqrt()),
        "mae-click|lifetime_mae": float((w * (p - y).abs()).sum() / ws),
        # NMSE: the model's MSE relative to always predicting 1.
        "nmse-click|lifetime_nmse": float((w * (p - y) ** 2).sum() / (w * (1 - y) ** 2).sum()),
        "weighted_avg-click|lifetime_weighted_avg": float((w * p).sum() / ws),
        "average-click|lifetime_label_average": float((w * y).sum() / ws),
        "weighted_sum_predictions-click|lifetime_weighted_sum_predictions": float((w * p).sum()),
        # Weighted too: with weights it is the summed weight of the positives.
        "num_positive_samples-click|lifetime_num_positive_samples": float((w * y).sum()),
        "sum_weights-click|lifetime_sum_weights": float(ws),
        "num_missing_labels-click|lifetime_num_missing_labels": 0.0,
    }
    rows = []
    for key, value in values.items():
        # With window_size = samples the window values repeat the lifetime
        # ones; list a window value only when there is no lifetime twin.
        twin = key.replace("|window_", "|lifetime_")
        if "throughput" in key or (twin != key and twin in values):
            continue
        reference = expected.get(key)
        rows.append(
            {
                "metric": key.split("-", 1)[0],
                "key": key.split("|", 1)[1],
                "value": round(value, 6),
                "direct formula": None if reference is None else round(reference, 6),
                "match": None
                if reference is None
                else math.isclose(value, reference, rel_tol=1e-4, abs_tol=1e-6),
            }
        )
    return {
        "rows": rows,
        "facts": {
            "metrics": len(metric_list),
            "reported values": len(rows),
            "checked against a formula": sum(r["match"] is not None for r in rows),
            "all checked values match": all(r["match"] for r in rows if r["match"] is not None),
            "throughput keys": sorted(k.split("|", 1)[1] for k in values if "throughput" in k),
        },
    }


def _ndcg_reference(
    p: torch.Tensor, y: torch.Tensor, sessions: torch.Tensor, exponential: bool
) -> float:
    """Mean NDCG over sessions: DCG of the predicted order over DCG of the ideal order."""
    scores = []
    for s in sessions.unique():
        mask = sessions == s
        gains = (2 ** y[mask] - 1) if exponential else y[mask]
        discount = 1 / torch.log2(torch.arange(2, int(mask.sum()) + 2, dtype=torch.float64))
        dcg = (gains[p[mask].argsort(descending=True)].double() * discount).sum()
        ideal = (gains.sort(descending=True).values.double() * discount).sum()
        scores.append(float(dcg / ideal) if ideal > 0 else 0.0)
    return sum(scores) / len(scores)


@demo("NDCG: ranking quality inside sessions")
def ndcg_sessions(
    sessions: int = 6, per_session: int = 8, noise: float = 0.5, exponential_gain: bool = False
) -> dict[str, Any]:
    """Rank metrics need to know which examples were shown together.

    The session id travels in the model output under "session_id", which the
    NDCG metric declares as a required input. torchrec reports 1 - NDCG by
    default so that, like NE, lower is better on a dashboard.
    """
    g = torch.Generator().manual_seed(0)
    n = sessions * per_session
    relevance = torch.rand(n, generator=g)
    # Graded relevance 0, 1, 2 (say: skipped, clicked, bought).
    y = (relevance * 3).floor()
    p = (relevance + noise * torch.randn(n, generator=g)).sigmoid()
    session_id = torch.arange(n) // per_session
    task = metrics_config.RecTaskInfo(name="feed")
    ndcg_cls = import_torchrec("torchrec.metrics.ndcg").NDCGMetric
    module = metric_module.RecMetricModule(
        batch_size=n,
        world_size=1,
        rec_tasks=[task],
        rec_metrics=rec_metric.RecMetricList(
            [
                ndcg_cls(
                    world_size=1,
                    my_rank=0,
                    batch_size=n,
                    tasks=[task],
                    window_size=n,
                    exponential_gain=exponential_gain,
                )
            ]
        ),
    )
    module.update({"prediction": p, "label": y, "weight": torch.ones(n), "session_id": session_id})
    reported = float(module.compute().resolve()["ndcg-feed|lifetime_ndcg"])
    reference = _ndcg_reference(p, y, session_id, exponential_gain)
    return {
        "facts": {
            "get_required_inputs()": module.get_required_inputs(),
            "reported lifetime_ndcg": round(reported, 6),
            "1 - NDCG by the formula": round(1 - reference, 6),
            "match": math.isclose(reported, 1 - reference, abs_tol=1e-6),
            "labels (graded)": sorted(set(y.tolist())),
        },
    }


@demo("Several tasks, weights and fused computation")
def multi_task(weight_negatives: float = 10.0, seed: int = 0) -> dict[str, Any]:
    """One module, two tasks (click and like), each read from its own output keys.

    Production data often keeps every click but only 1 in 10 non-clicks; a
    weight of 10 on each kept negative restores the true click rate. And
    RecComputeMode.FUSED_TASKS_COMPUTATION stacks the tasks into one tensor
    per state so all tasks update in a single kernel, with the same numbers.
    """
    g = torch.Generator().manual_seed(seed)
    n = 20000
    p_click = torch.rand(n, generator=g) * 0.6
    y_click = (torch.rand(n, generator=g) < p_click).float()
    p_like = torch.rand(n, generator=g) * 0.3
    y_like = (torch.rand(n, generator=g) < p_like).float()
    # Keep all clicks and 1 in `weight_negatives` non-clicks, weighting kept ones.
    keep = (y_click == 1) | (torch.rand(n, generator=g) < 1 / weight_negatives)
    weight = torch.where(y_click == 1, 1.0, weight_negatives)
    tasks = [
        metrics_config.RecTaskInfo(
            name=name,
            label_name=f"{name}_label",
            prediction_name=f"{name}_pred",
            weight_name=f"{name}_weight",
        )
        for name in ("click", "like")
    ]
    out = {
        "click_pred": p_click[keep], "click_label": y_click[keep], "click_weight": weight[keep],
        "like_pred": p_like[keep], "like_label": y_like[keep], "like_weight": weight[keep],
    }  # fmt: skip
    results = {}
    for mode in ("UNFUSED_TASKS_COMPUTATION", "FUSED_TASKS_COMPUTATION"):
        config = metrics_config.MetricsConfig(
            rec_tasks=tasks,
            rec_metrics={
                metrics_config.RecMetricEnum.CTR: metrics_config.RecMetricDef(
                    rec_task_indices=[0, 1]
                ),
                metrics_config.RecMetricEnum.NE: metrics_config.RecMetricDef(
                    rec_task_indices=[0, 1]
                ),
            },
            throughput_metric=None,
            state_metrics=[],
            rec_compute_mode=metrics_config.RecComputeMode[mode],
        )
        module = metric_module.generate_metric_module(
            metric_module.RecMetricModule,
            metrics_config=config,
            batch_size=int(keep.sum()),
            world_size=1,
            my_rank=0,
            state_metrics_mapping={},
            device=torch.device("cpu"),
        )
        module.update(out)
        results[mode] = {
            k: round(float(v.flatten()[0]), 6)
            for k, v in module.compute().resolve().items()
            if "lifetime" in k
        }
    unfused, fused = results.values()
    return {
        "values": unfused,
        "facts": {
            "examples kept": int(keep.sum()),
            "true click rate (all examples)": round(float(y_click.mean()), 4),
            "unweighted click rate of kept examples": round(float(y_click[keep].mean()), 4),
            "weighted lifetime_ctr (click task)": unfused["ctr-click|lifetime_ctr"],
            "fused == unfused": fused == unfused,
        },
    }
