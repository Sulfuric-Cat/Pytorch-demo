"""Every neuron method for one unit of conv2

From torch-tour captum/04, Layer and neuron attribution. Runs on its own; needs captum, torch.

Generated from src/torch_tour/ecosystem/captum/t04_layer_neuron.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import captum.attr as attr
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


MASKS = ("pixels", "2x2 blocks", "4x4 blocks", "rows", "columns", "quadrants")


def feature_mask(kind: str, size: int = 16) -> torch.Tensor:
    """Group pixels into features: every pixel with the same id moves together."""
    rows = torch.arange(size).view(size, 1).expand(size, size)
    cols = torch.arange(size).view(1, size).expand(size, size)
    if kind == "pixels":
        mask = rows * size + cols
    elif kind in ("2x2 blocks", "4x4 blocks"):
        block = int(kind[0])
        mask = (rows // block) * (size // block) + cols // block
    elif kind == "rows":
        mask = rows
    elif kind == "columns":
        mask = cols
    elif kind == "quadrants":
        mask = (rows // (size // 2)) * 2 + cols // (size // 2)
    else:
        raise ValueError(f"unknown mask {kind!r}; choose one of {MASKS}")
    # Shape (1, 1, H, W) broadcasts over the batch and channel of the input.
    return mask.reshape(1, 1, size, size).contiguous()


def _neuron_methods(
    model: ShapesCNN, layer: torch.nn.Module, references: torch.Tensor, cls: int
) -> dict[str, tuple[Callable[..., Any], dict[str, Any]]]:
    return {
        "NeuronGradient": (attr.NeuronGradient(model, layer).attribute, {}),
        "NeuronIntegratedGradients": (
            attr.NeuronIntegratedGradients(model, layer).attribute,
            {"n_steps": 32},
        ),
        # Conductance explains the neuron's share of one *output class*,
        # so it alone takes a target.
        "NeuronConductance": (
            attr.NeuronConductance(model, layer).attribute,
            {"target": cls, "n_steps": 32},
        ),
        "NeuronDeepLift": (attr.NeuronDeepLift(model, layer).attribute, {}),
        "NeuronDeepLiftShap": (
            attr.NeuronDeepLiftShap(model, layer).attribute,
            {"baselines": references},
        ),
        "NeuronGradientShap": (
            attr.NeuronGradientShap(model, layer).attribute,
            {"baselines": references, "n_samples": 16},
        ),
        "NeuronGuidedBackprop": (attr.NeuronGuidedBackprop(model, layer).attribute, {}),
        "NeuronDeconvolution": (attr.NeuronDeconvolution(model, layer).attribute, {}),
        "NeuronFeatureAblation": (
            attr.NeuronFeatureAblation(model, layer).attribute,
            {"feature_mask": feature_mask("2x2 blocks"), "perturbations_per_eval": 64},
        ),
    }


def neuron_gallery(
    index: int = 0, channel: int = 0, row: int = 3, col: int = 3, seed: int = 0
) -> dict[str, Any]:
    """Explain one hidden unit (a channel at one position of conv2) by input pixels.

    The unit is picked with `neuron_selector=(channel, row, col)`, an index
    into the layer output without the batch dimension. A conv2 unit sees an
    8x8 patch of the input (3x3 on the pooled map is 6x6 pixels before the
    pool, and conv1's 3x3 adds one pixel on each side), so every map is zero
    outside that receptive field. A callable selector (here: the
    channel's total activation) explains a whole feature map instead.
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]
    image, cls, facts = pick(trained, index)
    references = trained["x_train"][:8]
    selector = (channel, row, col)
    maps, rows = {}, []
    with quiet(), one_thread():
        with torch.no_grad():
            activation = attr.LayerActivation(model, model.conv2).attribute(image)
        methods = _neuron_methods(model, model.conv2, references, cls)
        for name, (attribute, kwargs) in methods.items():
            result = attribute(image.clone(), neuron_selector=selector, **kwargs).detach()
            maps[name] = result[0, 0]
            nonzero = (result[0, 0].abs() > 1e-8).nonzero()
            rows.append(
                {
                    "method": name,
                    # All of them share the NeuronAttribution interface:
                    # attribute(inputs, neuron_selector, ...).
                    "NeuronAttribution": isinstance(attribute.__self__, attr.NeuronAttribution),
                    "nonzero pixels": len(nonzero),
                    "rows touched": (int(nonzero[:, 0].min()), int(nonzero[:, 0].max()))
                    if len(nonzero)
                    else None,
                    "total": float(result.sum()),
                }
            )
        # A callable selector: the neuron is any scalar function of the layer
        # output per example, here the whole channel summed over positions.
        whole = attr.NeuronGradient(model, model.conv2).attribute(
            image.clone(), neuron_selector=lambda out: out[:, channel].sum((1, 2))
        )
        maps["NeuronGradient, whole channel"] = whole.detach()[0, 0]
    return {
        "image": image[0, 0],
        "maps": maps,
        "rows": rows,
        "unit activation": float(activation[0, channel, row, col]),
        "channel activation map": activation[0, channel].detach(),
        **facts,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(neuron_gallery())
