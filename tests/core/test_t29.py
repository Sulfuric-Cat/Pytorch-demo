"""Check that core/29 shows what its comments claim about CNNs, hooks and memory formats."""

from __future__ import annotations

import pytest
import torch

from torch_tour import data
from torch_tour.core import t29_cnn as topic
from torch_tour.env import Unavailable


def test_segment_digits_are_deterministic_and_drawn_from_segments():
    x, y = data.segment_digits(200, noise=0.0, seed=3)
    x2, y2 = data.segment_digits(200, noise=0.0, seed=3)
    assert torch.equal(x, x2) and torch.equal(y, y2)
    assert x.shape == (200, 1, 16, 16) and set(y.tolist()) == set(range(10))
    # Without noise only stroke pixels are lit, and an 8 lights every segment.
    assert set(x.unique().tolist()) == {0.0, 1.0}
    lit = x.sum(dim=(1, 2, 3))
    assert lit[y == 8].mean() > lit[y == 1].mean() * 2


def test_small_cnn_handles_any_image_size():
    torch.manual_seed(0)
    model = topic.SmallCNN(classes=10, channels=4)
    for size in (16, 28):
        assert model(torch.zeros(2, 1, size, size)).shape == (2, 10)


def test_training_learns_the_shapes_and_keeps_filters():
    records = list(topic.train_cnn(steps=40, filters_every=20))
    assert [r.step for r in records if r.filters is not None] == [1, 20, 40]
    assert records[0].filters.shape == (8, 1, 5, 5)
    assert records[-1].val_accuracy > 0.9
    assert records[-1].loss < records[0].loss


def test_training_logs_through_the_optional_writer(tmp_path):
    from torch_tour import tb
    from torch_tour.core.t28_training_loop import read_tags

    writer = tb.make_writer("core/29", run="cnn", root=tmp_path)
    list(topic.train_cnn(steps=5, filters_every=5, writer=writer))
    writer.close()
    tags = read_tags(tmp_path / "core-29" / "cnn")
    assert {"train/loss", "val/loss", "val/accuracy"} <= set(tags["scalars"])
    assert tags["images"] == ["filters/conv1"]


def test_training_demo_leaves_the_thread_count_alone():
    threads = torch.get_num_threads()
    steps = topic.train_cnn(steps=3)
    next(steps)
    assert torch.get_num_threads() == threads
    steps.close()


def test_filters_change_only_with_training():
    untouched = topic.filters_before_after(steps=0)
    assert torch.equal(untouched["before"], untouched["after"])
    out = topic.filters_before_after()
    assert out["change"].abs().max() > 0.1
    assert out["validation accuracy"] > 0.9
    ratios = torch.tensor(out["variation across rows / across columns"])
    # Some trained filters are clearly horizontal, some clearly vertical.
    assert ratios.max() > 5 and ratios.min() < 0.2


def test_hooks_capture_every_layer_and_are_removed():
    out = topic.feature_maps(index=2)
    assert out["shapes"] == {
        "conv1": (8, 16, 16),
        "relu1": (8, 16, 16),
        "pool": (8, 8, 8),
        "conv2": (16, 8, 8),
        "relu2": (16, 8, 8),
        "avgpool": (16, 2, 2),
        "flatten": (64,),
        "fc": (3,),
    }
    maps = out["maps"]
    assert torch.equal(maps["relu1"], maps["conv1"].clamp(min=0))
    assert torch.equal(maps["pool"], torch.nn.functional.max_pool2d(maps["relu1"], 2))
    assert out["hooks left on the model"] == 0
    assert sum(out["probabilities"].values()) == pytest.approx(1.0)


def test_confusion_matrix_counts_every_test_image():
    out = topic.confusion(steps=20)
    matrix = out["matrix"]
    assert matrix.shape == (10, 10) and int(matrix.sum()) == 500
    assert out["accuracy"] == pytest.approx(float(matrix.diag().sum()) / 500)
    shapes = topic.confusion(dataset="shapes", steps=60)
    assert shapes["matrix"].shape == (3, 3) and shapes["accuracy"] > 0.9


def test_channels_last_changes_strides_not_values():
    out = topic.channels_last(batch=2, size=16, repeats=1)
    assert out["strides, contiguous (NCHW)"] == (768, 256, 16, 1)
    assert out["strides, channels_last"] == (768, 1, 48, 3)
    assert out["x_cl.is_contiguous()"] is False
    assert out["x_cl.is_contiguous(memory_format=torch.channels_last)"] is True
    assert out["same values at the same index"] and out["outputs equal (allclose)"]
    assert out["output stays channels_last"] and out["conv weight is channels_last"]
    assert out["x_cl.contiguous().stride()"] == (768, 256, 16, 1)


def test_conv_output_is_channels_last_when_input_or_weight_is():
    # The claim behind the comment in channels_last(), checked on this machine's CPU.
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(3, 4, 3)
    x = torch.randn(1, 3, 8, 8)
    cl = torch.channels_last
    assert not conv(x).is_contiguous(memory_format=cl)
    assert conv(x.to(memory_format=cl)).is_contiguous(memory_format=cl)
    assert conv.to(memory_format=cl)(x).is_contiguous(memory_format=cl)


def test_augmentations_keep_or_change_the_label_as_claimed():
    rows = {r["operation"]: r for r in topic.augmentation()["rows"]}
    original = rows["original"]["accuracy with the original labels"]
    assert original > 0.95
    # A left-right flip keeps every label of this task.
    assert rows["flip"]["accuracy with the original labels"] > 0.95
    # A quarter turn swaps horizontal and vertical bars.
    assert rows["rot90"]["accuracy with the turned labels"] > 0.8
    assert rows["rot90"]["accuracy with the original labels"] < 0.6


def test_saliency_is_the_input_gradient_of_the_winning_score():
    out = topic.saliency(index=1)
    assert out["gradient"].shape == (16, 16)
    assert torch.equal(out["saliency"], out["gradient"].abs())
    assert out["model parameters got gradients"] is False
    # Compare one pixel with a finite difference.
    model = topic.trained(60, 0.3)["model"]
    winner = topic.DATASETS["shapes"].index(out["predicted class"])
    row, col = divmod(int(out["saliency"].argmax()), 16)
    image = out["image"].double()
    eps = 1e-4

    def score(img: torch.Tensor) -> float:
        with torch.no_grad():
            return float(model.double()(img[None, None])[0, winner])

    try:
        bumped = image.clone()
        bumped[row, col] += eps
        lowered = image.clone()
        lowered[row, col] -= eps
        estimate = (score(bumped) - score(lowered)) / (2 * eps)
    finally:
        # The cached model is shared with the other demos.
        model.float()
    assert estimate == pytest.approx(float(out["gradient"][row, col]), rel=1e-3, abs=1e-4)


def test_mnist_needs_the_download_toggle():
    with pytest.raises(Unavailable, match="download=False"):
        next(topic.mnist())
