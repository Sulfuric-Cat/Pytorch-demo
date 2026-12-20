"""Self-influence finds the mislabeled training examples

From torch-tour captum/06, Concepts and influential examples. Runs on its own; needs captum, torch.

Generated from src/torch_tour/ecosystem/captum/t06_concept_influence.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import tempfile
import time
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import captum.influence as influence
import torch
from torch import nn
from torch.utils.data import TensorDataset


def _generator(seed: int) -> torch.Generator:
    # A private Generator keeps the global RNG untouched, so calling a data
    # helper never changes the random numbers of the demo that called it.
    return torch.Generator().manual_seed(seed)


def shapes_images(
    n: int = 256, size: int = 16, noise: float = 0.1, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tiny grayscale images of three shapes (0 horizontal bar, 1 vertical bar, 2 square).

    Small enough for a CNN to learn in a second, and simple enough that the
    learned filters are recognisable as edge detectors.
    """
    g = _generator(seed)
    images = torch.zeros(n, 1, size, size)
    labels = torch.randint(0, 3, (n,), generator=g)
    for i, label in enumerate(labels.tolist()):
        r = int(torch.randint(2, size - 6, (1,), generator=g))
        c = int(torch.randint(2, size - 6, (1,), generator=g))
        if label == 0:
            images[i, 0, r : r + 2, 1 : size - 1] = 1.0
        elif label == 1:
            images[i, 0, 1 : size - 1, c : c + 2] = 1.0
        else:
            images[i, 0, r : r + 5, c : c + 5] = 1.0
    images += noise * torch.randn(images.shape, generator=g)
    return images.clamp(0, 1), labels


CLASSES = ("horizontal bar", "vertical bar", "square")


@contextlib.contextmanager
def one_thread() -> Iterator[None]:
    """Run tiny-model code on a single thread, then restore the setting.

    For tensors this small the thread pool costs more than the arithmetic, and
    on a busy machine the hand-offs stall: 60 training steps of the CNN below
    took 0.4 s on one thread and 8 s on four while other processes were busy.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """Hide Captum's informational UserWarnings for the enclosed code.

    Captum warns every time it sets requires_grad on an input or hooks a
    ReLU. The messages are true but repeat dozens of times in a gallery.
    catch_warnings restores the warning filters on exit.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


class ShapesCNN(nn.Module):
    """conv 3x3 -> ReLU -> max pool -> conv 3x3 -> ReLU -> average pool to 2x2 -> linear.

    Every ReLU is its own module and used once: DeepLift, GuidedBackprop and
    LRP replace the backward pass of each nonlinearity through module hooks,
    so a functional `torch.relu` or a reused ReLU module would be invisible
    to them (or double counted). The flatten is done in forward because LRP
    only accepts layer types it has rules for.
    """

    def __init__(self, channels: int = 6, classes: int = 3) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, channels, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(channels, 8, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.avgpool = nn.AdaptiveAvgPool2d(2)
        self.fc = nn.Linear(8 * 2 * 2, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu1(self.conv1(x)))
        x = self.avgpool(self.relu2(self.conv2(x)))
        return self.fc(x.flatten(1))


def _train_with_checkpoints(
    folder: Path, n_flipped: int, seed: int, epochs: int = 30, every: int = 6
) -> dict[str, Any]:
    """Train ShapesCNN with SGD on 128 images, some with a wrong label, saving checkpoints.

    TracIn sums over checkpoints because influence accumulates during
    training: a mislabeled example pulls the model while it is being fit.
    """
    x, y = shapes_images(128, noise=0.2, seed=seed)
    g = torch.Generator().manual_seed(seed)
    flipped = torch.randperm(len(y), generator=g)[:n_flipped]
    labels = y.clone()
    labels[flipped] = (y[flipped] + 1) % 3
    torch.manual_seed(seed)
    model = ShapesCNN()
    lr = 0.1
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    checkpoints = []
    for epoch in range(epochs):
        for i in range(0, len(x), 32):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x[i : i + 32]), labels[i : i + 32]).backward()
            optimizer.step()
        if (epoch + 1) % every == 0:
            path = folder / f"epoch{epoch + 1}.pt"
            torch.save(model.state_dict(), path)
            checkpoints.append(str(path))
    model.eval()
    return {
        "model": model,
        "x": x,
        "labels": labels,
        "true": y,
        "flipped": flipped,
        "checkpoints": checkpoints,
        "lr": lr,
    }


def _loader(lr: float):
    def load(model: nn.Module, path: str) -> float:
        # Captum's default loader also reads a "learning_rate" key; plain
        # state dicts are simpler, and TracIn weights each checkpoint by lr.
        model.load_state_dict(torch.load(path, weights_only=True))
        return lr

    return load


def self_influence(n_flipped: int = 6, seed: int = 0) -> dict[str, Any]:
    """Rank training examples by how much each one influences its own loss.

    A correctly labeled example is easy: its gradient is small once the
    model fits it. A mislabeled one fights the rest of the data, keeps a
    large gradient at every checkpoint, and so has a large self-influence.
    TracInCP uses the gradients of all layers; TracInCPFast only those of the
    final linear layer, computed in closed form from its input and the
    output gradient, which is far cheaper.
    """
    with tempfile.TemporaryDirectory() as tmp, quiet(), one_thread():
        run = _train_with_checkpoints(Path(tmp), n_flipped, seed)
        dataset = TensorDataset(run["x"], run["labels"])
        common = {
            "train_dataset": dataset,
            "checkpoints": run["checkpoints"],
            "checkpoints_load_func": _loader(run["lr"]),
            "batch_size": 32,
        }
        methods = {
            # Per-example gradients by looping inside the batch: the loss
            # must then return one value per example (reduction="none").
            "TracInCP (all layers)": influence.TracInCP(
                run["model"], loss_fn=nn.CrossEntropyLoss(reduction="none"), **common
            ),
            "TracInCPFast (fc only)": influence.TracInCPFast(
                run["model"],
                final_fc_layer="fc",
                loss_fn=nn.CrossEntropyLoss(reduction="sum"),
                **common,
            ),
        }
        rows, scores = [], {}
        flipped = set(run["flipped"].tolist())
        for name, method in methods.items():
            start = time.perf_counter()
            values = method.self_influence()
            seconds = time.perf_counter() - start
            top = values.topk(n_flipped).indices.tolist()
            scores[name] = values
            rows.append(
                {
                    "method": name,
                    "mislabeled among the top": f"{len(flipped & set(top))} of {n_flipped}",
                    "is a TracInCPBase": isinstance(method, influence.TracInCPBase),
                    "is a DataInfluence": isinstance(method, influence.DataInfluence),
                    "seconds": seconds,
                }
            )
    order = scores["TracInCP (all layers)"].argsort(descending=True)
    return {
        "rows": rows,
        "self-influence": scores,
        "mislabeled": sorted(flipped),
        "top images": run["x"][order[:8], 0],
        "top titles": [
            f"#{int(i)} label {CLASSES[int(run['labels'][i])]}"
            + (" (flipped)" if int(i) in flipped else "")
            for i in order[:8]
        ],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(self_influence())
