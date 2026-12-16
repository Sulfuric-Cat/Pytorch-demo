"""captum/01 · Gradient-based attribution.

An attribution method answers "which input features made the model output
this score?". The gradient-based family answers it with backward passes: the
plain gradient (Saliency), gradient times input, integrals of the gradient
along a path from a baseline (Integrated Gradients), and rule-based backward
passes (DeepLift, LRP, guided backprop). They disagree in instructive ways,
so this topic runs all of them on the same image of a small CNN trained in
the demo, and checks the completeness property that some of them promise.

Docs: https://captum.ai/api/attribution.html
      https://captum.ai/api/integrated_gradients.html
      https://captum.ai/api/base_classes.html
      https://captum.ai/docs/attribution_algorithms
"""

from __future__ import annotations

import contextlib
import copy
import time
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import nn

from torch_tour import data
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

captum = optional_import("captum")
attr = optional_import("captum.attr")
lrp_rules = optional_import("captum.attr._utils.lrp_rules")

TOPIC = Topic(
    id="captum/01",
    title="Gradient-based attribution",
    summary=(
        "Every gradient-based attribution method of Captum on the same image of a small "
        "CNN trained in the demo: Saliency, InputXGradient, IntegratedGradients (baselines, "
        "integration methods and the convergence delta), DeepLift and DeepLiftShap, "
        "GradientShap, GuidedBackprop, Deconvolution, GuidedGradCam and LRP with its "
        "propagation rules, plus the base class hierarchy they share."
    ),
    requires=("lib:captum",),
    apis=(
        Api("captum.attr.Attribution"),
        Api("captum.attr.Attribution.get_name"),
        Api("captum.attr.Attribution.has_convergence_delta"),
        Api("captum.attr.Attribution.compute_convergence_delta"),
        Api("captum.attr.GradientAttribution"),
        Api("captum.attr.PerturbationAttribution"),
        Api("captum.attr.LayerAttribution"),
        Api("captum.attr.NeuronAttribution"),
        Api("captum.attr.IntegratedGradients"),
        Api("captum.attr.IntegratedGradients.attribute"),
        Api("captum.attr.Saliency"),
        Api("captum.attr.InputXGradient"),
        Api("captum.attr.DeepLift"),
        Api("captum.attr.DeepLiftShap"),
        Api("captum.attr.GradientShap"),
        Api("captum.attr.GuidedBackprop"),
        Api("captum.attr.Deconvolution"),
        Api("captum.attr.GuidedGradCam"),
        Api("captum.attr.LRP"),
        Api(
            "captum.attr._utils.lrp_rules.EpsilonRule",
            url="https://captum.ai/api/lrp.html",
        ),
        Api(
            "captum.attr._utils.lrp_rules.GammaRule",
            url="https://captum.ai/api/lrp.html",
        ),
        Api(
            "captum.attr._utils.lrp_rules.Alpha1_Beta0_Rule",
            url="https://captum.ai/api/lrp.html",
        ),
    ),
    docs=(
        "https://captum.ai/api/",
        "https://captum.ai/docs/attribution_algorithms",
        "https://captum.ai/docs/algorithms_comparison_matrix",
        "https://arxiv.org/abs/1703.01365",
    ),
)

CLASSES = ("horizontal bar", "vertical bar", "square")


# ---------------------------------------------------------------------------
# Shared by the Captum topics: one small CNN, trained inside each demo call
# ---------------------------------------------------------------------------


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
    x_train, y_train = data.shapes_images(n_train, noise=noise, seed=seed)
    # A different seed gives new images: validation data, not a copy.
    x_val, y_val = data.shapes_images(64, noise=noise, seed=seed + 1000)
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


def blurred(image: torch.Tensor, kernel: int = 5) -> torch.Tensor:
    """A box-blurred copy: a baseline that keeps brightness but removes shape."""
    return nn.functional.avg_pool2d(image, kernel, stride=1, padding=kernel // 2)


def baseline_for(image: torch.Tensor, kind: str, seed: int = 0) -> torch.Tensor:
    """The reference input integrated-gradient style methods start from."""
    if kind == "zeros":
        return torch.zeros_like(image)
    if kind == "blurred":
        return blurred(image)
    if kind == "uniform noise":
        g = torch.Generator().manual_seed(seed)
        return torch.rand(image.shape, generator=g)
    if kind == "mean pixel":
        return torch.full_like(image, float(image.mean()))
    raise ValueError(f"unknown baseline {kind!r}")


BASELINES = ("zeros", "blurred", "uniform noise", "mean pixel")


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------


@demo("The attribution class hierarchy")
def class_hierarchy() -> dict[str, Any]:
    """Every public attribution class in captum.attr and the base class it extends.

    Captum sorts its algorithms by what they explain and how: primary methods
    (GradientAttribution, PerturbationAttribution) explain the model output in
    terms of the input, LayerAttribution in terms of a hidden layer, and
    NeuronAttribution explains one hidden unit. Knowing the base class tells
    you the shape of `attribute`'s result before reading its docs.
    """
    bases = {
        attr.Attribution,
        attr.GradientAttribution,
        attr.PerturbationAttribution,
        attr.LayerAttribution,
        attr.NeuronAttribution,
    }
    edges = []
    rows = []
    for name in sorted(dir(attr)):
        cls = getattr(attr, name)
        if not (isinstance(cls, type) and issubclass(cls, attr.Attribution)):
            continue
        # The nearest captum ancestor is the first one in the method
        # resolution order that is itself an Attribution subclass.
        parents = [
            p.__name__ for p in cls.__bases__ if issubclass(p, attr.Attribution) and p is not cls
        ]
        edges += [(name, parent) for parent in parents]
        family = [b.__name__ for b in bases if issubclass(cls, b) and b is not attr.Attribution]
        rows.append({"class": name, "extends": ", ".join(parents), "families": ", ".join(family)})
    return {"edges": edges, "rows": rows, "base classes": sorted(b.__name__ for b in bases)}


def _gradient_methods(model: ShapesCNN, image: torch.Tensor, references: torch.Tensor) -> dict:
    """name -> (attribution method, keyword arguments for its attribute call)."""
    zeros = torch.zeros_like(image)
    return {
        "Saliency": (attr.Saliency(model), {"abs": True}),
        "InputXGradient": (attr.InputXGradient(model), {}),
        "IntegratedGradients": (
            attr.IntegratedGradients(model),
            {"baselines": zeros, "n_steps": 50, "return_convergence_delta": True},
        ),
        "DeepLift": (
            attr.DeepLift(model),
            {"baselines": zeros, "return_convergence_delta": True},
        ),
        # The Shap variants average over a distribution of baselines: here a
        # handful of real training images, so "absence" means "a typical image".
        "DeepLiftShap": (
            attr.DeepLiftShap(model),
            {"baselines": references, "return_convergence_delta": True},
        ),
        "GradientShap": (
            attr.GradientShap(model),
            {
                "baselines": references,
                "n_samples": 20,
                "stdevs": 0.1,
                "return_convergence_delta": True,
            },
        ),
        "GuidedBackprop": (attr.GuidedBackprop(model), {}),
        "Deconvolution": (attr.Deconvolution(model), {}),
        # Grad-CAM of the last convolution, upsampled to the input and
        # multiplied with the guided-backprop map.
        "GuidedGradCam": (attr.GuidedGradCam(model, model.conv2), {}),
        "LRP": (attr.LRP(model), {"return_convergence_delta": True}),
    }


@demo("All ten gradient methods on one image")
def gradient_gallery(index: int = 0, target: str = "predicted", seed: int = 0) -> dict[str, Any]:
    """Run every gradient-based method on the same image and class.

    Methods with a convergence delta promise completeness: their attributions
    should add up to the output difference between the input and the
    baseline. The delta is how far they miss. Saliency, guided backprop and
    deconvolution make no such promise; they only rank pixels.
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]
    image, cls, facts = pick(trained, index, target)
    references = trained["x_train"][:8]
    maps: dict[str, torch.Tensor] = {}
    rows = []
    with quiet(), one_thread():
        for name, (method, kwargs) in _gradient_methods(model, image, references).items():
            start = time.perf_counter()
            # A fresh leaf tensor per method: some methods set requires_grad
            # on their input, and none should see another's leftovers.
            result = method.attribute(image.clone().requires_grad_(), target=cls, **kwargs)
            seconds = time.perf_counter() - start
            attribution, delta = result if isinstance(result, tuple) else (result, None)
            maps[name] = attribution.detach()[0, 0]
            rows.append(
                {
                    "method": name,
                    "get_name()": method.get_name(),
                    "has_convergence_delta()": method.has_convergence_delta(),
                    # Shap methods return one delta per baseline or sample.
                    "mean |delta|": None if delta is None else float(delta.abs().mean()),
                    "sum of attribution": float(attribution.sum()),
                    "seconds": seconds,
                }
            )
    return {"image": image[0, 0], "maps": maps, "rows": rows, **facts}


@demo("Integrated Gradients: baselines, integration rules and the convergence delta")
def integrated_gradients(
    index: int = 0,
    baseline: str = "zeros",
    n_steps: int = 32,
    method: str = "gausslegendre",
    seed: int = 0,
) -> dict[str, Any]:
    """Integrate the gradient along the straight path from a baseline to the image.

    Completeness: the attributions sum to F(image) - F(baseline) exactly in
    the limit, and approximately for a finite number of steps. The delta
    curves show how fast each quadrature rule gets there; Gauss-Legendre
    needs far fewer steps than the Riemann sums. `compute_convergence_delta`
    recomputes the gap for attributions you already have.
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]
    image, cls, facts = pick(trained, index)
    reference = baseline_for(image, baseline, seed)
    ig = attr.IntegratedGradients(model)
    with quiet(), one_thread():
        attribution, delta = ig.attribute(
            image,
            baselines=reference,
            target=cls,
            n_steps=n_steps,
            method=method,
            # internal_batch_size splits the n_steps scaled copies into chunks,
            # trading speed for memory on big inputs. Results are the same.
            internal_batch_size=16,
            return_convergence_delta=True,
        )
        recomputed = ig.compute_convergence_delta(
            attribution, start_point=reference, end_point=image, target=cls
        )
        with torch.no_grad():
            gap = float(model(image)[0, cls] - model(reference)[0, cls])
        # Convergence of the five quadrature rules over the number of steps.
        steps = [2, 4, 8, 16, 32, 64]
        rules = ["riemann_left", "riemann_right", "riemann_middle", "riemann_trapezoid"]
        rules.append("gausslegendre")
        curves = {
            rule: [
                float(
                    ig.attribute(
                        image,
                        baselines=reference,
                        target=cls,
                        n_steps=n,
                        method=rule,
                        return_convergence_delta=True,
                    )[1].abs()
                )
                for n in steps
            ]
            for rule in rules
        }
    return {
        "image": image[0, 0],
        "baseline": reference[0, 0],
        "attribution": attribution.detach()[0, 0],
        "F(image) - F(baseline)": gap,
        "sum of attributions": float(attribution.sum()),
        "convergence delta": float(delta),
        "compute_convergence_delta (same)": float(recomputed),
        "steps": steps,
        "|delta| by rule": curves,
        **facts,
    }


@demo("DeepLiftShap and GradientShap: a distribution of baselines")
def shap_baselines(
    index: int = 0, n_baselines: int = 8, n_samples: int = 20, stdevs: float = 0.1, seed: int = 0
) -> dict[str, Any]:
    """Explain against many references instead of one, and average.

    DeepLiftShap runs DeepLift once per baseline and averages. DeepLift's
    multipliers are exact for linear layers and ReLUs, but this network has a
    max pool, and when the baseline's maxima sit at other pixels than the
    input's, completeness breaks: the per-baseline deltas are far from zero
    (with an average pool instead they are exactly zero). GradientShap picks
    random points between noisy copies of the input and random baselines and
    averages gradient times (input - baseline): an expected-gradients
    estimate whose individual deltas are large and only meaningful on average.
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]
    image, cls, facts = pick(trained, index)
    references = trained["x_train"][:n_baselines]
    with quiet(), one_thread():
        dls, dls_delta = attr.DeepLiftShap(model).attribute(
            image, baselines=references, target=cls, return_convergence_delta=True
        )
        # GradientShap draws random samples; fixing the global seed makes the
        # picture reproducible (the method has no generator argument).
        torch.manual_seed(seed)
        gs, gs_delta = attr.GradientShap(model).attribute(
            image,
            baselines=references,
            n_samples=n_samples,
            stdevs=stdevs,
            target=cls,
            return_convergence_delta=True,
        )
        with torch.no_grad():
            expected = float(model(image)[0, cls] - model(references)[:, cls].mean())
    return {
        "image": image[0, 0],
        "baselines": references[:, 0],
        "DeepLiftShap": dls.detach()[0, 0],
        "GradientShap": gs.detach()[0, 0],
        "DeepLiftShap deltas (one per baseline)": dls_delta.detach(),
        "GradientShap deltas (one per sample)": gs_delta.detach(),
        "F(x) - mean F(baselines)": expected,
        "DeepLiftShap attribution sum": float(dls.sum()),
        "GradientShap attribution sum": float(gs.sum()),
        **facts,
    }


def _lrp_rule(name: str) -> Callable[[], Any]:
    rules = {
        "epsilon (default)": lambda: lrp_rules.EpsilonRule(epsilon=1e-9),
        "epsilon 0.25": lambda: lrp_rules.EpsilonRule(epsilon=0.25),
        "gamma 0.25": lambda: lrp_rules.GammaRule(gamma=0.25),
        "alpha1-beta0": lambda: lrp_rules.Alpha1_Beta0_Rule(),
    }
    return rules[name]


LRP_RULES = ("epsilon (default)", "epsilon 0.25", "gamma 0.25", "alpha1-beta0")


@demo("LRP: relevance propagation rules")
def lrp_rules_compared(index: int = 0, seed: int = 0) -> dict[str, Any]:
    """Layer-wise relevance propagation with each rule on the convolutions.

    LRP redistributes the output score backwards layer by layer. The rule of
    each layer decides how: epsilon absorbs some relevance to stabilise
    small denominators, gamma favours positive weights, alpha1-beta0 keeps
    only positive contributions. A layer's rule is set through its `rule`
    attribute; unset layers get the default (epsilon) rule. The delta shows
    how much relevance was lost on the way: biases absorb relevance too. With
    the default tiny epsilon everywhere, LRP of a ReLU network equals
    InputXGradient (the gallery above shows the same sum for both).
    """
    trained = train_shapes(seed=seed)
    image, cls, facts = pick(trained, index)
    maps, rows = {}, []
    with quiet(), one_thread():
        for name in LRP_RULES:
            # A deep copy per rule: LRP stores the rule on the layer object,
            # and the next run must not inherit it.
            model = copy.deepcopy(trained["model"])
            for layer in (model.conv1, model.conv2):
                layer.rule = _lrp_rule(name)()
            attribution, delta = attr.LRP(model).attribute(
                image.clone(), target=cls, return_convergence_delta=True
            )
            maps[name] = attribution.detach()[0, 0]
            with torch.no_grad():
                score = float(model(image)[0, cls])
            rows.append(
                {
                    "rule on conv layers": name,
                    "output score": score,
                    "sum of relevance": float(attribution.sum()),
                    "delta": float(delta),
                }
            )
    return {"image": image[0, 0], "maps": maps, "rows": rows, **facts}
