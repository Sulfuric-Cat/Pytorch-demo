"""Check that core/27 shows what its comments claim about schedulers and weight averaging."""

from __future__ import annotations

import math

import pytest
import torch

from torch_tour.core import t27_schedulers as topic


def test_gallery_has_all_fifteen_schedulers_with_known_values():
    curves = topic.scheduler_gallery(steps=100, base_lr=0.1, step_size=25, gamma=0.5, warmup=10)
    assert list(curves) == list(topic._SCHEDULERS) and len(curves) == 15
    assert all(len(values) == 100 for values in curves.values())
    assert curves["StepLR"][24] == pytest.approx(0.1) and curves["StepLR"][25] == pytest.approx(
        0.05
    )
    assert curves["MultiStepLR"][49] == pytest.approx(0.1)
    assert curves["MultiStepLR"][75] == pytest.approx(0.025)
    assert curves["ConstantLR"][9] == pytest.approx(0.025)
    assert curves["ConstantLR"][10] == pytest.approx(0.1)
    assert curves["LinearLR"][0] == pytest.approx(0.01) and curves["LinearLR"][10] == pytest.approx(
        0.1
    )
    # ExponentialLR was given the per-step factor that halves the lr every step_size steps.
    assert curves["ExponentialLR"][25] == pytest.approx(0.05)
    assert curves["CosineAnnealingLR"][50] == pytest.approx(0.001 + 0.099 * 0.5)
    assert curves["PolynomialLR"][50] == pytest.approx(0.1 * 0.25)
    # The warm restart jumps back to the base lr after T_0 = 30 steps.
    assert curves["CosineAnnealingWarmRestarts"][30] == pytest.approx(0.1)
    assert max(curves["OneCycleLR"]) == pytest.approx(0.1, rel=1e-3)
    assert curves["ReduceLROnPlateau"][0] == 0.1 and curves["ReduceLROnPlateau"][-1] < 0.1


def test_sequential_matches_the_closed_form_and_chained_does_not_reach_the_peak():
    out = topic.warmup_cosine(steps=100, warmup=10, base_lr=0.1)
    assert out["max |SequentialLR - closed form|"] < 1e-9
    peaks = out["peak lr"]
    assert peaks["SequentialLR(LinearLR -> CosineAnnealingLR)"] == pytest.approx(0.1)
    chained = peaks["ChainedScheduler([LinearLR, CosineAnnealingLR])"]
    # At the end of the warmup the chained cosine has already run for 10 of 100 steps.
    assert chained == pytest.approx(0.1 * 0.5 * (1 + math.cos(math.pi * 10 / 100)))


def test_plateau_cuts_by_the_factor_and_respects_patience():
    out = topic.plateau(steps=80, patience=5, factor=0.5)
    assert out["cuts at steps"], "the synthetic loss must stall at least once"
    assert set(out["lr"]) <= {0.1 * 0.5**k for k in range(8)}
    gaps = [b - a for a, b in zip(out["cuts at steps"], out["cuts at steps"][1:], strict=False)]
    assert all(gap > 5 for gap in gaps)
    patient = topic.plateau(steps=80, patience=15, factor=0.5)
    assert len(patient["cuts at steps"]) < len(out["cuts at steps"])


def test_momentum_moves_against_the_learning_rate():
    out = topic.momentum_cycling(steps=100, max_lr=0.1)
    for name, series in out.items():
        peak = max(range(100), key=lambda i: series["lr"][i])
        assert series["momentum"][peak] == pytest.approx(min(series["momentum"]), abs=1e-3), name
    one_cycle = out["OneCycleLR (SGD)"]
    assert one_cycle["lr"][0] == pytest.approx(0.1 / 25)
    assert min(one_cycle["momentum"]) == pytest.approx(0.85, abs=1e-3)
    assert max(one_cycle["momentum"]) == pytest.approx(0.95)


def test_scheduler_first_skips_the_initial_lr_and_warns():
    out = topic.step_order()
    assert out["lr used, optimizer first"] == [1.0, 0.5, 0.25, 0.125]
    assert out["lr used, scheduler first"] == [0.5, 0.25, 0.125, 0.0625]
    assert "before `optimizer.step()`" in out["warning"]
    assert out["get_last_lr()"] == out["param_groups lr"]
    assert len(set(out["stepped once per epoch"])) == 4
    assert len(set(out["stepped once per batch"])) == 20


def test_resume_needs_both_state_dicts():
    out = topic.state_and_resume(total=20, stop_at=7)
    assert out["resumed equals uninterrupted"] is True
    assert out["forgotten state equals uninterrupted"] is False
    assert out["scheduler state_dict"]["last_epoch"] == 7


def test_per_group_schedules():
    out = topic.per_group_schedules(steps=60)
    cosine = out["CosineAnnealingLR (one schedule, two base lrs)"]
    ratios = [h / b for h, b in zip(cosine["head"], cosine["backbone"], strict=True) if b > 0]
    assert ratios == pytest.approx([10.0] * len(ratios))
    frozen = out["LambdaLR (a function per group)"]
    assert frozen["backbone"][:20] == [0.0] * 20 and frozen["backbone"][20] == 0.01
    assert set(frozen["head"]) == {0.1}
    one_cycle = out["OneCycleLR (a max_lr per group)"]
    assert max(one_cycle["backbone"]) == pytest.approx(0.02, rel=1e-2)
    assert max(one_cycle["head"]) == pytest.approx(0.3, rel=1e-2)


def test_state_is_loaded_by_position_unless_a_hook_uses_the_names():
    out = topic.named_parameter_state()
    assert out["param_names in the saved state"] == ["fc.weight", "fc.bias"]
    assert out["no hook: shape of the buffer given to the bias"] == (4, 3)
    assert out["with hook: shape of the buffer given to the bias"] == (4,)
    assert out["fc1 and fc2 both got fc's momentum buffer"] is True
    assert out["the two buffers are separate tensors"] is True
    assert out["lr after loading (the saved 0.01 replaced 0.5)"] == 0.01


def test_swa_is_the_running_mean_and_ema_follows_its_recurrence():
    out = topic.averaging_functions(decay=0.9)
    history = out["history"]
    for name in ("SWA (default)", "SWA, get_swa_avg_fn()", "SWA, get_swa_multi_avg_fn()"):
        assert history[name] == pytest.approx([1.0, 1.5, 2.0, 2.5]), name
    for name in ("EMA, get_ema_avg_fn(decay)", "EMA, get_ema_multi_avg_fn(decay)"):
        assert history[name] == pytest.approx(out["expected EMA"], rel=1e-5), name
    assert out["expected EMA"] == pytest.approx([1.0, 1.1, 1.29, 1.561])
    assert history["custom avg_fn: maximum so far"] == [1.0, 2.0, 3.0, 4.0]
    assert out["n_averaged"] == 4 and out["averaged model output for x=1"] == pytest.approx(2.5)


def test_averaged_weights_are_steadier_than_the_raw_ones():
    records = list(topic.swa_training(steps=80, swa_start=40))
    assert len(records) == 80
    assert "SWA" not in records[39].val_loss and "SWA" in records[40].val_loss
    rows = {row["weights"]: row for row in topic.summarize_averaging(records, last=30)}
    assert rows["SWA"]["standard deviation"] < rows["raw"]["standard deviation"]
    assert rows["EMA"]["standard deviation"] < rows["raw"]["standard deviation"]
    # SWALR holds the lr at swa_lr (0.2) once its annealing is over.
    assert records[-1].lr == pytest.approx(0.2)
    projected = topic.project_weights(records)
    assert set(projected) == {"raw", "SWA", "EMA"}
    assert tuple(projected["raw"].shape) == (40, 2)
    # The SWA weights move less than the raw weights they average.
    assert projected["SWA"].std(dim=0).sum() < projected["raw"].std(dim=0).sum()


def test_update_bn_makes_the_statistics_match_the_averaged_weights():
    out = topic.update_bn_effect()
    assert out["buffers equal the last model's (use_buffers=False)"] is True
    assert out["buffers equal the last model's (use_buffers=True)"] is False
    before, after = out["statistics before update_bn"], out["statistics after update_bn"]
    for key in before:
        assert before[key] > 1e-2 and after[key] < 1e-4, key


def test_training_demo_logs_to_tensorboard(tmp_path):
    from torch_tour import tb

    writer = tb.make_writer("core/27", run="test", root=tmp_path)
    list(topic.swa_training(steps=10, swa_start=5, writer=writer))
    writer.close()
    assert list((tmp_path / "core-27" / "test").glob("events.out.tfevents.*"))
    assert torch.get_default_dtype() == torch.float32
