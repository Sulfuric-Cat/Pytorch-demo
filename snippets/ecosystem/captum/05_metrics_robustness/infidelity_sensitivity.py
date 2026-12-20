"""Infidelity and sensitivity of six attribution methods

From torch-tour captum/05, Metrics and robustness. Runs on its own; needs captum, torch.

Generated from src/torch_tour/ecosystem/captum/t05_metrics_robustness.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import captum.attr as attr
import captum.metrics as metrics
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


def pick(
    trained: dict[str, Any], index: int, target: str = "predicted"
) -> tuple[torch.Tensor, int, dict[str, Any]]:
    """One validation image (1, 1, 16, 16), the class to explain, and facts about it."""
    image = trained["x_val"][index : index + 1].clone()
    with torch.no_grad():
        probs = trained["model"](image).softmax(-1)[0]
    predicted = int(probs.argmax())
    cls = predicted if target == "predicted" else CLASSES.index(target)
    facts = {
        "true class": CLASSES[int(trained["y_val"][index])],
        "predicted class": CLASSES[predicted],
        "explained class": CLASSES[cls],
        "probabilities": {c: round(float(p), 3) for c, p in zip(CLASSES, probs, strict=True)},
        "validation accuracy": trained["accuracy"],
    }
    return image, cls, facts


def _methods(model: torch.nn.Module) -> dict[str, Callable[..., torch.Tensor]]:
    """Explanation functions: (inputs, target) -> attributions of the inputs' shape."""
    saliency = attr.Saliency(model)
    tunnel = attr.NoiseTunnel(saliency)
    return {
        "Saliency": lambda x, target: saliency.attribute(x, target=target, abs=False),
        "InputXGradient": attr.InputXGradient(model).attribute,
        "IntegratedGradients": lambda x, target: attr.IntegratedGradients(model).attribute(
            x, target=target, n_steps=16
        ),
        "DeepLift": attr.DeepLift(model).attribute,
        "GuidedBackprop": attr.GuidedBackprop(model).attribute,
        "SmoothGrad": lambda x, target: tunnel.attribute(
            x, nt_type="smoothgrad", nt_samples=8, stdevs=0.1, target=target, abs=False
        ),
    }


def infidelity_sensitivity(
    index: int = 0, noise: float = 0.1, radius: float = 0.05, n_perturb: int = 16, seed: int = 0
) -> dict[str, Any]:
    """Score each explanation: lower is better for both numbers.

    infidelity perturbs the input with random noise I and compares the
    predicted change (attributions dotted with I) with the actual change of
    the output, as a mean squared error. With `normalize=True` Captum first
    rescales the attributions by the best-fitting constant, so a method is
    not punished for a mere scale. sensitivity_max re-runs the explanation
    on inputs moved by at most `radius` and reports the largest relative
    change of the attribution.
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]
    image, cls, facts = pick(trained, index)
    g = torch.Generator().manual_seed(seed)

    def perturb(inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # infidelity wants (perturbation, perturbed input); the perturbation
        # is what was *removed*, so it is input minus perturbed input.
        noise_ = noise * torch.randn(inputs.shape, generator=g)
        return noise_, inputs - noise_

    rows = []
    with quiet(), one_thread():
        for name, explain in _methods(model).items():
            # Some of the methods sample noise from the global generator.
            torch.manual_seed(seed)
            attributions = explain(image.clone().requires_grad_(), target=cls).detach()
            infid = metrics.infidelity(
                model,
                perturb,
                image,
                attributions,
                target=cls,
                n_perturb_samples=n_perturb,
                normalize=True,
            )
            sens = metrics.sensitivity_max(
                explain,
                image.clone().requires_grad_(),
                perturb_radius=radius,
                n_perturb_samples=n_perturb // 2,
                target=cls,
            )
            rows.append(
                {"method": name, "infidelity": float(infid), "sensitivity_max": float(sens)}
            )
    return {"rows": rows, **facts}


if __name__ == "__main__":
    from pprint import pprint

    pprint(infidelity_sensitivity())
