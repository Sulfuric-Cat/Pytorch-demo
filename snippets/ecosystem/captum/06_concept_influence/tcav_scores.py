"""TCAV: does the model use the concept 'horizontal'?

From torch-tour captum/06, Concepts and influential examples. Runs on its own; needs captum, torch.

Generated from src/torch_tour/ecosystem/captum/t06_concept_influence.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import tempfile
import warnings
from collections.abc import Iterator
from typing import Any

import captum.concept as concept
import torch
from torch import nn
from torch.utils.data import DataLoader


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


def train_shapes(
    steps: int = 30, noise: float = 0.2, seed: int = 0, n_train: int = 192
) -> dict[str, Any]:
    """Train `ShapesCNN` full-batch on synthetic bar and square images.

    Every Captum demo calls this itself instead of sharing a cached model, so
    no demo can see state left behind by another (LRP, for example, attaches
    a `rule` attribute to every layer it visits).
    """
    x_train, y_train = shapes_images(n_train, noise=noise, seed=seed)
    # A different seed gives new images: validation data, not a copy.
    x_val, y_val = shapes_images(64, noise=noise, seed=seed + 1000)
    torch.manual_seed(seed)
    model = ShapesCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    with one_thread():
        for _ in range(steps):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x_train), y_train).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            accuracy = float((model(x_val).argmax(1) == y_val).float().mean())
    # Attribution needs gradients with respect to the input only. Freezing the
    # weights keeps the backward passes from filling .grad on every parameter.
    model.requires_grad_(False)
    return {
        "model": model,
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "accuracy": accuracy,
    }


class TorchLinearClassifier(concept.Classifier if concept else object):  # type: ignore[misc]
    """A Classifier for TCAV trained with plain torch (no scikit-learn).

    TCAV's default classifier wraps scikit-learn's SGDClassifier; the
    interface is three methods: train on (activation, concept id) batches
    and report accuracy, return one weight row per class, and the class ids
    in the same order. The weight row of a concept is its CAV.
    """

    def __init__(self, steps: int = 100, seed: int = 0) -> None:
        self.steps = steps
        self.seed = seed
        self._weights: torch.Tensor | None = None
        self._classes: list[int] = []

    def train_and_eval(
        self, dataloader: DataLoader, test_split_ratio: float = 0.33, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        xs, ys = zip(*dataloader, strict=True)
        x, y = torch.cat(xs).flatten(1), torch.cat(ys)
        classes = y.unique()
        self._classes = classes.tolist()
        index = torch.searchsorted(classes, y)
        g = torch.Generator().manual_seed(self.seed)
        order = torch.randperm(len(x), generator=g)
        n_test = int(len(x) * test_split_ratio)
        test, train = order[:n_test], order[n_test:]
        torch.manual_seed(self.seed)
        linear = nn.Linear(x.shape[1], len(classes))
        optimizer = torch.optim.Adam(linear.parameters(), lr=0.05)
        # TCAV may call this under no_grad; training needs gradients.
        with torch.enable_grad():
            for _ in range(self.steps):
                optimizer.zero_grad()
                nn.functional.cross_entropy(linear(x[train]), index[train]).backward()
                optimizer.step()
        self._weights = linear.weight.detach()
        with torch.no_grad():
            accuracy = (linear(x[test]).argmax(1) == index[test]).float().mean()
        return {"accs": accuracy}

    def weights(self) -> torch.Tensor:
        assert self._weights is not None, "call train_and_eval first"
        return self._weights

    def classes(self) -> list[int]:
        return self._classes


def stripes(n: int, horizontal: bool, seed: int) -> torch.Tensor:
    """Concept images: one to three full-length thin lines, plus noise.

    They are not the bars the model was trained on (thinner, several, full
    width), which is the point of a concept: an idea, not training data.
    """
    g = torch.Generator().manual_seed(seed)
    images = torch.zeros(n, 1, 16, 16)
    for i in range(n):
        for _ in range(int(torch.randint(1, 4, (1,), generator=g))):
            p = int(torch.randint(0, 16, (1,), generator=g))
            if horizontal:
                images[i, 0, p, :] = 1.0
            else:
                images[i, 0, :, p] = 1.0
    return (images + 0.2 * torch.randn(images.shape, generator=g)).clamp(0, 1)


def random_images(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return 0.6 * torch.rand(n, 1, 16, 16, generator=g)


def tcav_scores(
    layers: tuple[str, ...] = ("conv1", "conv2"),
    n_concept: int = 40,
    n_random: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """TCAV score of 'horizontal stripes' and 'vertical stripes' for each class and layer.

    For each concept, a linear classifier separates the layer's activations
    on concept images from those on random images; its weight vector is the
    concept activation vector (CAV). The TCAV score of a class is the share
    of that class's images whose score increases along the CAV (a positive
    directional derivative). Repeating against several random sets shows
    whether a score is stable or noise: a meaningful concept scores near 0
    or 1 against every random set.
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]

    def make(cid: int, name: str, images: torch.Tensor) -> Any:
        # A concept is an id, a name and an iterable of input batches.
        return concept.Concept(cid, name, DataLoader(images, batch_size=20))

    horizontal = make(0, "horizontal stripes", stripes(n_concept, True, seed + 1))
    vertical = make(1, "vertical stripes", stripes(n_concept, False, seed + 2))
    randoms = [
        make(2 + i, f"random {i}", random_images(n_concept, seed + 10 + i)) for i in range(n_random)
    ]
    sets = [[c, r] for c in (horizontal, vertical) for r in randoms]
    scores = {}
    with tempfile.TemporaryDirectory() as tmp, quiet(), one_thread():
        # CAVs and activations are cached under save_path, keyed by model_id.
        tcav = concept.TCAV(
            model, layers=list(layers), classifier=TorchLinearClassifier(seed=seed), save_path=tmp
        )
        for cls, name in enumerate(CLASSES):
            images = trained["x_val"][trained["y_val"] == cls][:16]
            scores[name] = tcav.interpret(images, experimental_sets=sets, target=cls)
        cavs = tcav.compute_cavs(sets)
    rows = []
    for cls_name, result in scores.items():
        for c_name, prefix in (("horizontal", "0-"), ("vertical", "1-")):
            for layer in layers:
                per_random = [
                    float(result[key][layer]["sign_count"][0])
                    for key in result
                    if key.startswith(prefix)
                ]
                rows.append(
                    {
                        "class": cls_name,
                        "concept": c_name,
                        "layer": layer,
                        "TCAV score (mean)": sum(per_random) / len(per_random),
                        "against each random set": per_random,
                    }
                )
    accuracy = [
        {
            "experimental set": key,
            "layer": layer,
            "CAV classifier accuracy": float(cav.stats["accs"]),
        }
        for key, per_layer in cavs.items()
        for layer, cav in per_layer.items()
    ]
    return {
        "rows": rows,
        "cav accuracy": accuracy,
        "concept examples": {
            "horizontal stripes": stripes(4, True, seed + 1)[:, 0],
            "vertical stripes": stripes(4, False, seed + 2)[:, 0],
            "random": random_images(4, seed + 10)[:, 0],
        },
        "TCAV is a ConceptInterpreter": issubclass(concept.TCAV, concept.ConceptInterpreter),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(tcav_scores())
