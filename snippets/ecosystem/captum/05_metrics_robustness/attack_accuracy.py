"""Accuracy under FGSM and PGD attacks

From torch-tour captum/05, Metrics and robustness. Runs on its own; needs captum, torch.

Generated from src/torch_tour/ecosystem/captum/t05_metrics_robustness.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator
from typing import Any

import captum.robust as robust
import torch
from torch import nn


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


def attack_accuracy(
    epsilons: tuple[float, ...] = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3),
    pgd_steps: int = 10,
    show_epsilon: float = 0.15,
    seed: int = 0,
) -> dict[str, Any]:
    """Validation accuracy when every image may change by at most epsilon per pixel.

    FGSM takes one step of size epsilon along the sign of the loss gradient.
    PGD takes several smaller steps and projects back into the epsilon box
    after each, which usually makes it the stronger attack. On this small
    network that holds at small budgets; at larger ones FGSM's single
    full-size step flips more images than PGD's small steps (which return
    the last iterate, not the best). Any attack only gives an upper bound on
    robust accuracy. `lower_bound`/`upper_bound` keep pixels in [0, 1].
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]
    x, y = trained["x_val"], trained["y_val"]
    fgsm = robust.FGSM(model, lower_bound=0.0, upper_bound=1.0)
    pgd = robust.PGD(model, lower_bound=0.0, upper_bound=1.0)
    curves: dict[str, list[float]] = {"FGSM": [], "PGD": []}
    examples: dict[str, torch.Tensor] = {}
    with quiet(), one_thread():
        for eps in epsilons:
            adv_fgsm = fgsm.perturb(x, epsilon=eps, target=y)
            # PGD's step size of a quarter of the radius lets it cross the box
            # in four steps and still refine with the rest.
            adv_pgd = pgd.perturb(
                x, radius=eps, step_size=max(eps / 4, 1e-6), step_num=pgd_steps, target=y
            )
            with torch.no_grad():
                for name, adv in (("FGSM", adv_fgsm), ("PGD", adv_pgd)):
                    curves[name].append(float((model(adv).argmax(1) == y).float().mean()))
        adv_fgsm = fgsm.perturb(x[:6], epsilon=show_epsilon, target=y[:6])
        adv_pgd = pgd.perturb(
            x[:6],
            radius=show_epsilon,
            step_size=show_epsilon / 4,
            step_num=pgd_steps,
            target=y[:6],
        )
        with torch.no_grad():
            examples = {
                "clean": x[:6, 0],
                "FGSM": adv_fgsm[:, 0],
                "PGD": adv_pgd[:, 0],
                "FGSM - clean": (adv_fgsm - x[:6])[:, 0],
            }
            predictions = {
                name: [CLASSES[int(i)] for i in model(images[:, None]).argmax(1)]
                for name, images in (
                    ("clean", x[:6, 0]),
                    ("FGSM", adv_fgsm[:, 0]),
                    ("PGD", adv_pgd[:, 0]),
                )
            }
    return {
        "epsilons": list(epsilons),
        "accuracy": curves,
        "examples": examples,
        "predictions": predictions,
        "largest pixel change (FGSM)": float((adv_fgsm - x[:6]).abs().max()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(attack_accuracy())
