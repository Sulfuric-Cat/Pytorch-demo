"""Every layer method at one layer

From torch-tour captum/04, Layer and neuron attribution. Runs on its own; needs captum, torch.

Generated from src/torch_tour/ecosystem/captum/t04_layer_neuron.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import copy
import time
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


def _layer_methods(
    model: ShapesCNN, layer: torch.nn.Module, references: torch.Tensor
) -> dict[str, tuple[Callable[..., Any], dict[str, Any]]]:
    """name -> (attribute function, keyword arguments) for every layer method."""
    return {
        # Activations themselves: no target, no gradient. The baseline for
        # everything else, and what Grad-CAM weights.
        "LayerActivation": (attr.LayerActivation(model, layer).attribute, {"_no_target": True}),
        "LayerGradientXActivation": (attr.LayerGradientXActivation(model, layer).attribute, {}),
        "LayerGradCam": (attr.LayerGradCam(model, layer).attribute, {}),
        "LayerConductance": (attr.LayerConductance(model, layer).attribute, {"n_steps": 32}),
        "InternalInfluence": (attr.InternalInfluence(model, layer).attribute, {"n_steps": 32}),
        "LayerIntegratedGradients": (
            attr.LayerIntegratedGradients(model, layer).attribute,
            {"n_steps": 32},
        ),
        "LayerDeepLift": (attr.LayerDeepLift(model, layer).attribute, {}),
        "LayerDeepLiftShap": (
            attr.LayerDeepLiftShap(model, layer).attribute,
            {"baselines": references},
        ),
        "LayerGradientShap": (
            attr.LayerGradientShap(model, layer).attribute,
            {"baselines": references, "n_samples": 16},
        ),
        "LayerFeatureAblation": (attr.LayerFeatureAblation(model, layer).attribute, {}),
    }


def layer_gallery(index: int = 0, layer: str = "conv2", seed: int = 0) -> dict[str, Any]:
    """Attribute the class score to each unit of one hidden layer.

    The result has the layer's shape (channels x height x width). Summing
    over channels gives a spatial map; summing over positions gives one score
    per channel. LayerGradCam already averages its gradients spatially and
    returns one map. LRP and FeaturePermutation have their own requirements
    and run separately below the table.
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]
    module = getattr(model, layer)
    image, cls, facts = pick(trained, index)
    references = trained["x_train"][:8]
    spatial, per_channel, rows = {}, {}, []
    with quiet(), one_thread():
        for name, (attribute, kwargs) in _layer_methods(model, module, references).items():
            kwargs = dict(kwargs)
            target = None if kwargs.pop("_no_target", False) else cls
            start = time.perf_counter()
            # The weights are frozen, so gradients only reach the layer if
            # the input asks for them: LayerDeepLift hooks the layer's input
            # tensor and fails on one that does not require grad.
            inputs = image.clone().requires_grad_()
            if target is None:
                result = attribute(inputs)
            else:
                result = attribute(inputs, target=target, **kwargs)
            seconds = time.perf_counter() - start
            result = result.detach()[0]
            spatial[name] = result.sum(0)
            # Grad-CAM has one channel only: nothing to compare across channels.
            if result.shape[0] > 1:
                per_channel[name] = result.sum((1, 2))
            rows.append(
                {
                    "method": name,
                    "result shape": tuple(result.shape),
                    "total": float(result.sum()),
                    "seconds": seconds,
                }
            )
        # LayerLRP needs LRP's rules on every layer, and leaves them on the
        # model: run it on a copy so the other methods stay untouched.
        lrp_model = copy.deepcopy(model)
        lrp = attr.LayerLRP(lrp_model, getattr(lrp_model, layer)).attribute(image, target=cls)
        spatial["LayerLRP"] = lrp.detach()[0].sum(0)
        per_channel["LayerLRP"] = lrp.detach()[0].sum((1, 2))
        rows.append(
            {
                "method": "LayerLRP",
                "result shape": tuple(lrp.shape[1:]),
                "total": float(lrp.sum()),
                "seconds": None,
            }
        )
        # Permutation shuffles a unit's values across the batch, so it
        # needs a batch: 16 validation images, of which ours is the first.
        batch = torch.cat([image, trained["x_val"][index + 1 : index + 16]])

        # In captum 0.9.0 LayerFeaturePermutation applies `target` twice and
        # fails on an int target; a forward function that already returns the
        # class score per example, with target=None, avoids it.
        def class_score(x: torch.Tensor) -> torch.Tensor:
            return model(x)[:, cls]

        perm = attr.LayerFeaturePermutation(class_score, module).attribute(batch)
        spatial["LayerFeaturePermutation"] = perm.detach()[0].sum(0)
        per_channel["LayerFeaturePermutation"] = perm.detach()[0].sum((1, 2))
        rows.append(
            {
                "method": "LayerFeaturePermutation",
                "result shape": tuple(perm.shape[1:]),
                "total": float(perm[0].sum()),
                "seconds": None,
            }
        )
    return {
        "image": image[0, 0],
        "spatial (summed over channels)": spatial,
        "per channel (summed over positions)": per_channel,
        "rows": rows,
        **facts,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(layer_gallery())
