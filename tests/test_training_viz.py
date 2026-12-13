"""The shared training loop, datasets and plotting helpers."""

from __future__ import annotations

import io

import pytest
import torch
from torch import nn

from torch_tour import data, tb, training, viz


def _png(fig) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    return buffer.getvalue()


def test_fit_learns_moons_and_logs_to_tensorboard(tmp_path):
    x, y = data.moons(200, seed=1)
    model = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    writer = tb.make_writer("core/99", run="test", root=tmp_path)
    steps = list(
        training.fit(
            model,
            nn.CrossEntropyLoss(),
            optimizer,
            training.full_batch(x, y),
            steps=60,
            metrics={"accuracy": training.accuracy},
            writer=writer,
            per_layer=True,
            histogram_every=30,
        )
    )
    writer.close()
    assert len(steps) == 60
    assert steps[-1].loss < steps[0].loss
    assert steps[-1].metrics["accuracy"] > 0.8
    assert steps[0].grad_norm > 0 and steps[0].layer_grad_norms
    assert list((tmp_path / "core-99" / "test").glob("events.out.tfevents.*")), (
        "no TensorBoard event file written"
    )
    columns = training.history(steps)
    assert columns["step"][-1] == 60 and len(columns["accuracy"]) == 60


def test_fit_stops_when_batches_run_out():
    model = nn.Linear(2, 2)
    batches = [(torch.randn(4, 2), torch.randint(0, 2, (4,)))] * 3
    steps = list(
        training.fit(
            model,
            nn.CrossEntropyLoss(),
            torch.optim.SGD(model.parameters(), 0.1),
            batches,
            steps=10,
        )
    )
    assert len(steps) == 3


@pytest.mark.parametrize(
    ("make", "shape"),
    [
        (lambda: data.moons(100), (100, 2)),
        (lambda: data.spirals(90, classes=3), (90, 2)),
        (lambda: data.blobs(90, classes=3, dim=4), (90, 4)),
        (lambda: data.regression_1d(50), (50, 1)),
        (lambda: data.shapes_images(32, size=16), (32, 1, 16, 16)),
    ],
)
def test_datasets_are_deterministic(make, shape):
    (x1, y1), (x2, y2) = make(), make()
    assert tuple(x1.shape) == shape and len(y1) == shape[0]
    assert torch.equal(x1, x2) and torch.equal(y1, y2)


def test_signal_helpers():
    assert tuple(data.sine_wave(seconds=0.1, sample_rate=8000).shape) == (1, 800)
    video = data.moving_square_video(frames=6, size=32)
    assert tuple(video.shape) == (6, 3, 32, 32) and video.dtype == torch.uint8


def test_figures_render():
    x, y = data.moons(60)
    model = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 2))
    figures = [
        viz.tensor_heatmap(torch.arange(12.0).reshape(3, 4), title="t"),
        viz.tensor_heatmap(torch.randn(40, 40)),
        viz.heatmap_grid({"a": torch.eye(3), "b": torch.arange(5), "c": torch.tensor(1.0)}),
        viz.category_matrix([["a", "b"], ["b", "b"]], ["r0", "r1"], ["c0", "c1"]),
        viz.line_chart({"loss": [3, 2, 1], "val": [3, 2.5, 2]}, logy=True),
        viz.bar_chart({"eager": 1.0, "compiled": 0.4}, ylabel="ms"),
        viz.bar_chart({"a": 1.0, "b": 2.0}, horizontal=True),
        viz.decision_boundary(model, x, y),
        viz.image_grid(torch.rand(6, 1, 8, 8), columns=3, titles=list("abcdef")),
        viz.image_grid(torch.rand(4, 3, 8, 8)),
    ]
    for fig in figures:
        assert _png(fig).startswith(b"\x89PNG")


def test_autograd_graph_as_mermaid():
    w = torch.randn(3, requires_grad=True)
    x = torch.randn(3)
    loss = ((w * x).sum() + w.pow(2).sum()).tanh()
    text = viz.autograd_mermaid(loss, names={"w": w})
    assert text.startswith("flowchart BT")
    assert "TanhBackward0" in text and "MulBackward0" in text and "w<br/>(3)" in text
    assert "no graph" in viz.autograd_mermaid(torch.ones(2))
