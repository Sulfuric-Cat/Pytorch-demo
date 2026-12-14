"""Check that core/28 shows what its comments claim about training loops and TensorBoard."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from torch_tour.core import t28_training_loop as topic


def test_problem_split_is_disjoint_and_keeps_all_classes():
    problem = topic.make_problem("spirals", n=300, val_fraction=0.25, seed=1)
    assert len(problem.x_train) == 225 and len(problem.x_val) == 75
    assert set(problem.y_train.tolist()) == {0, 1, 2} == set(problem.y_val.tolist())
    assert tuple(problem.grid.shape) == (60 * 60, 2)
    # Row r, column c of a reshaped grid result belongs to (grid_x[c], grid_y[r]).
    assert problem.grid[1, 0] == problem.grid_x[1] and problem.grid[1, 1] == problem.grid_y[0]


def test_hand_written_loop_learns_and_follows_its_schedule():
    records = list(topic.loop_by_hand(steps=60, lr=0.05))
    assert [r.step for r in records] == list(range(1, 61))
    assert records[-1].loss < records[0].loss
    assert records[-1].val_accuracy > 0.8
    # Cosine annealing: starts at lr and has fallen to nearly zero by the last step.
    assert records[0].lr == pytest.approx(0.05) and records[-1].lr < 0.001
    assert all(r.grad_norm > 0 for r in records)


def test_fit_demo_yields_boundaries_and_layer_norms():
    records = list(topic.fit_mlp(steps=40, boundary_every=20, depth=2))
    with_boundary = [r.step for r in records if r.boundary is not None]
    assert with_boundary == [1, 20, 40]
    assert tuple(records[-1].boundary.shape) == (60, 60)
    assert set(records[-1].boundary.unique().tolist()) <= {0, 1}
    # Two hidden layers and the output layer: three weights and three biases.
    assert len(records[0].layer_grad_norms) == 6
    assert records[-1].val_accuracy > 0.8


def test_same_seed_gives_the_same_run():
    a = [r.loss for r in topic.fit_mlp(steps=15, boundary_every=100)]
    b = [r.loss for r in topic.fit_mlp(steps=15, boundary_every=100)]
    assert a == b


def test_overfitting_shows_in_validation_only():
    records = list(topic.overfitting(train_size=40, steps=250))
    summary = topic.summarize(records)
    assert summary["final train loss"] < 0.05
    assert summary["best validation loss at step"] < 100
    assert summary["final validation loss"] > 2 * summary["best validation loss"]
    assert summary["validation loss - train loss at the end"] > 0.5


def test_training_demos_leave_the_thread_count_alone():
    threads = torch.get_num_threads()
    steps = topic.fit_mlp(steps=5)
    next(steps)
    # Between two records the consumer must see the normal setting.
    assert torch.get_num_threads() == threads
    steps.close()
    assert torch.get_num_threads() == threads


def test_eval_and_grad_modes():
    out = topic.eval_modes()
    assert out["train(): two passes give the same output"] is False
    assert out["eval(): two passes give the same output"] is True
    assert out["train(): forward changed BatchNorm.running_mean"] is True
    assert out["eval(): forward changed BatchNorm.running_mean"] is False
    assert out["eval() alone: output.requires_grad"] is True
    assert out["no_grad: output.requires_grad"] is False
    assert out["no_grad: output.is_inference()"] is False
    assert out["inference_mode: output.is_inference()"] is True
    assert "Inference tensors cannot be saved" in out["inference tensor used in a later graph"]
    assert out["no_grad tensor used in a later graph"] == "worked"
    assert torch.is_grad_enabled()


def test_resume_is_exact_only_with_all_state():
    out = topic.checkpoint_resume(epochs=4, stop_after=2)
    assert out["resumed run equals the uninterrupted run"] is True
    assert out["max weight difference: everything restored"] == 0.0
    for part in ("optimizer state", "scheduler state", "shuffle generator"):
        assert out[f"max weight difference: {part} left out"] > 1e-4, part


def test_tensorboard_tour_writes_every_kind(tmp_path):
    out = topic.tensorboard_tour(run="test")
    log_dir = Path(out["log_dir"])
    # conftest points TORCH_TOUR_RUNS at a temporary folder.
    assert log_dir == tmp_path / "runs" / "core-28" / "test"
    assert all((log_dir / name).is_file() for name in out["event files"])
    tags = out["tags"]
    assert tags["scalars"] == ["loss/train"]
    assert tags["histograms"] == ["weights/first_layer"]
    assert tags["images"] == ["figures/loss", "shapes/batch", "shapes/first"]
    assert tags["audio"] == ["audio/tone"]
    assert tags["graph"] == ["model graph"]
    assert "notes/text_summary" in tags["tensors"] and "pr/class_1" in tags["tensors"]
    assert "mesh/tetrahedron_VERTEX" in tags["tensors"]
    assert "custom_scalars__config__" in tags["tensors"]
    # add_scalars and add_hparams write into sub-run folders of their own.
    assert set(out["tags in sub-runs"]) == {
        "hparams",
        "loss_comparison_train",
        "loss_comparison_val",
    }
    assert out["tags in sub-runs"]["hparams"]["scalars"] == ["hparam/accuracy", "hparam/loss"]
    assert "projector_config.pbtxt" in out["other files"]

    methods = [call["method"] for call in out["calls"]]
    expected = [name for name in topic._WRITER_METHODS if name != "add_video"]
    if topic.video_support():
        # Without moviepy the method would log nothing, so it must be reported as skipped.
        assert "add_video" in out["skipped"] and "add_video" not in methods
    else:
        expected = list(topic._WRITER_METHODS)
        assert "video/square" in tags["images"]
    assert sorted(methods) == sorted(expected)


def test_training_logs_through_the_optional_writer(tmp_path):
    from torch_tour import tb

    writer = tb.make_writer("core/28", run="fit", root=tmp_path)
    list(topic.fit_mlp(steps=10, writer=writer))
    writer.close()
    tags = topic.read_tags(tmp_path / "core-28" / "fit")
    assert {"train/loss", "train/lr", "val/loss", "val/accuracy"} <= set(tags["scalars"])
