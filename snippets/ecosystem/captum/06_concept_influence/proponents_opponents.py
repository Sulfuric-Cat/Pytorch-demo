"""Proponents and opponents of one test image

From torch-tour captum/06, Concepts and influential examples. Runs on its own; needs captum, torch.

Generated from src/torch_tour/ecosystem/captum/t06_concept_influence.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import tempfile
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import captum.influence as influence
import captum.influence._utils.nearest_neighbors as nearest_neighbors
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


class BruteForceNeighbors(nearest_neighbors.NearestNeighbors if nearest_neighbors else object):  # type: ignore[misc]
    """Exact nearest neighbors by dot product, in plain torch.

    TracInCPFastRandProj's default index is Annoy, an optional dependency.
    For a few hundred training examples a matrix product is exact and fast.
    """

    def setup(self, data: torch.Tensor) -> None:
        self.data = data.flatten(1)

    def get_nearest_neighbors(
        self, query: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores, indices = (query.flatten(1) @ self.data.T).topk(k, dim=1)
        return indices, scores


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


def proponents_opponents(
    test_index: int = 0, k: int = 4, projection_dim: int = 16, n_flipped: int = 6, seed: int = 0
) -> dict[str, Any]:
    """The training images that most helped (proponents) and hurt (opponents) one prediction.

    TracIn's influence of a training example on a test example is the sum,
    over checkpoints, of learning rate times the dot product of their loss
    gradients. Mislabeled training examples have large gradients and so
    appear among the strongest proponents or opponents of many test images:
    a known property of gradient-based influence, which some variants
    normalise away. TracInCPFastRandProj projects the gradients to a few
    dimensions and looks up neighbours in an index, trading exactness for
    speed on big datasets (`projection_dim=0` here means no projection, and
    then it agrees with TracInCPFast exactly). SimilarityInfluence ignores
    training dynamics and ranks by cosine similarity of activations.
    """
    x_test, y_test = shapes_images(16, noise=0.2, seed=seed + 500)
    test = (x_test[test_index : test_index + 1], y_test[test_index : test_index + 1])
    with tempfile.TemporaryDirectory() as tmp, quiet(), one_thread():
        run = _train_with_checkpoints(Path(tmp), n_flipped, seed)
        dataset = TensorDataset(run["x"], run["labels"])
        common = {
            "train_dataset": dataset,
            "checkpoints": run["checkpoints"],
            "checkpoints_load_func": _loader(run["lr"]),
            "batch_size": 32,
        }
        sum_loss = nn.CrossEntropyLoss(reduction="sum")
        tracin = {
            "TracInCP": influence.TracInCP(
                run["model"], loss_fn=nn.CrossEntropyLoss(reduction="none"), **common
            ),
            "TracInCPFast": influence.TracInCPFast(
                run["model"], final_fc_layer="fc", loss_fn=sum_loss, **common
            ),
            "TracInCPFastRandProj": influence.TracInCPFastRandProj(
                run["model"],
                final_fc_layer=run["model"].fc,
                loss_fn=sum_loss,
                nearest_neighbors=BruteForceNeighbors(),
                projection_dim=projection_dim or None,
                seed=seed,
                **common,
            ),
        }
        found: dict[str, dict[str, Any]] = {}
        for name, method in tracin.items():
            pro = method.influence(test, k=k, proponents=True)
            entry = {"proponents": pro.indices[0].tolist(), "scores": pro.influence_scores[0]}
            # The random-projection index only answers proponent queries.
            if name != "TracInCPFastRandProj":
                opp = method.influence(test, k=k, proponents=False)
                entry["opponents"] = opp.indices[0].tolist()
            found[name] = entry
        # Similarity influence stores activations of the training images on
        # disk; two layers are given because captum 0.9.0 fails with one.
        similar = influence.SimilarityInfluence(
            run["model"],
            layers=["avgpool", "fc"],
            influence_src_dataset=run["x"],
            activation_dir=tmp,
            batch_size=32,
        ).influence(test[0], top_k=k)
        indices, values = similar["fc"]
        found["SimilarityInfluence (fc)"] = {
            "proponents": indices[0].tolist(),
            "scores": values[0],
        }
    with torch.no_grad():
        predicted = int(run["model"](test[0]).argmax())
    flipped = set(run["flipped"].tolist())
    exact = set(found["TracInCPFast"]["proponents"])
    agreement = len(exact & set(found["TracInCPFastRandProj"]["proponents"])) / k

    def describe(index: int) -> str:
        label = CLASSES[int(run["labels"][index])]
        return f"#{index} {label}" + (" (flipped)" if index in flipped else "")

    return {
        "test image": test[0][0, 0],
        "test label": CLASSES[int(test[1])],
        "predicted": CLASSES[predicted],
        "found": found,
        "RandProj proponents shared with TracInCPFast": agreement,
        "train images": run["x"][:, 0],
        "descriptions": {i: describe(i) for i in range(len(run["x"]))},
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(proponents_opponents())
