"""captum/02 · Perturbation-based attribution.

Perturbation methods never look inside the model. They change the input
(blank out a patch, shuffle a column, drop a feature from a coalition), run
the model again and attribute the change in output. That makes them work on
any black box, at the price of many forward passes. This topic counts those
passes for every method, shows what the feature mask controls, compares the
Lime surrogate models, and checks how the sampling methods converge to the
exact Shapley values on a small tabular problem.

Docs: https://captum.ai/api/occlusion.html
      https://captum.ai/api/feature_ablation.html
      https://captum.ai/api/shapley_value_sampling.html
      https://captum.ai/api/lime.html
      https://captum.ai/api/kernel_shap.html
      https://captum.ai/api/utilities.html#linear-models
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
from torch import nn

from torch_tour.ecosystem.captum.t01_gradient_attribution import (
    one_thread,
    pick,
    quiet,
    train_shapes,
)
from torch_tour.env import Unavailable, missing, optional_import
from torch_tour.registry import Api, Topic, demo

attr = optional_import("captum.attr")
lime_module = optional_import("captum.attr._core.lime")
linear_models = optional_import("captum._utils.models.linear_model")
surrogate_base = optional_import("captum._utils.models.model")

_SURROGATES_URL = "https://captum.ai/api/utilities.html#linear-models"
_LIME_URL = "https://captum.ai/api/lime.html"

TOPIC = Topic(
    id="captum/02",
    title="Perturbation-based attribution",
    summary=(
        "Occlusion with its window and stride, FeatureAblation and feature masks, "
        "FeaturePermutation, ShapleyValueSampling and exact ShapleyValues, Lime with each "
        "surrogate linear model, LimeBase assembled from its parts, and KernelShap. Every "
        "method's forward passes are counted, and the methods are compared with each other "
        "and with exact Shapley values."
    ),
    requires=("lib:captum",),
    apis=(
        Api("captum.attr.Occlusion"),
        Api("captum.attr.Occlusion.attribute"),
        Api("captum.attr.FeatureAblation"),
        Api("captum.attr.FeatureAblation.attribute"),
        Api("captum.attr.FeaturePermutation"),
        Api("captum.attr.ShapleyValueSampling"),
        Api("captum.attr.ShapleyValues"),
        Api("captum.attr.Lime"),
        Api("captum.attr.LimeBase"),
        Api("captum.attr.LimeBase.attribute"),
        Api("captum.attr.KernelShap"),
        Api("captum.attr.KernelShap.kernel_shap_perturb_generator"),
        Api("captum.attr._core.lime.get_exp_kernel_similarity_function"),
        Api("captum._utils.models.model.Model"),
        Api("captum._utils.models.model.Model.representation"),
        Api("captum._utils.models.linear_model.SkLearnLasso"),
        Api("captum._utils.models.linear_model.SkLearnRidge"),
        Api("captum._utils.models.linear_model.SkLearnLinearRegression"),
        Api("captum._utils.models.linear_model.SkLearnLinearModel"),
        Api("captum._utils.models.linear_model.SkLearnLinearModel.fit"),
        Api("captum._utils.models.linear_model.SGDLasso"),
        Api("captum._utils.models.linear_model.SGDRidge"),
        Api("captum._utils.models.linear_model.SGDLinearModel"),
    ),
    docs=(
        "https://captum.ai/api/",
        "https://captum.ai/docs/attribution_algorithms#perturbation-based-attribution",
        "https://arxiv.org/abs/1602.04938",
        "https://arxiv.org/abs/1705.07874",
    ),
)

MASKS = ("pixels", "2x2 blocks", "4x4 blocks", "rows", "columns", "quadrants")
FEATURES = ("a: linear", "b: sine", "c: weak", "d: noise", "e: noise", "f: noise")


class ForwardCounter:
    """Wrap a model and count how often, and on how many rows, it is called.

    Perturbation methods accept any callable as `forward_func`, so the count
    costs nothing to collect. Rows matter more than calls: batching
    (`perturbations_per_eval`) cuts the calls but not the work.
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.calls = 0
        self.rows = 0

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        self.rows += x.shape[0]
        with torch.no_grad():
            return self.model(x)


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


def _require_sklearn() -> None:
    gap = missing("lib:sklearn")
    if gap is not None:
        raise Unavailable(
            "Lime and KernelShap fit their default surrogate with scikit-learn, which is "
            "not installed (the captum extra does not pull it in).",
            "Install scikit-learn into the environment, or use the SGD surrogates.",
        )


def train_tabular(seed: int = 0, steps: int = 150) -> dict[str, Any]:
    """A two-class MLP on six features, of which three matter.

    The label depends on 2a + sin(2b) + 0.5c; d, e and f are noise. A good
    attribution method should rank a > b > c and give the noise little.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(512, 6, generator=g)
    y = (2 * x[:, 0] + torch.sin(2 * x[:, 1]) + 0.5 * x[:, 2] > 0).long()
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    with one_thread():
        for _ in range(steps):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x), y).backward()
            optimizer.step()
    model.eval().requires_grad_(False)
    with torch.no_grad():
        accuracy = float((model(x).argmax(1) == y).float().mean())
    return {"model": model, "x": x, "y": y, "accuracy": accuracy}


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------


@demo("Occlusion: slide a patch over the image")
def occlusion(
    index: int = 0, window: int = 4, stride: int = 2, baseline: float = 0.0, seed: int = 0
) -> dict[str, Any]:
    """Replace a window of pixels by `baseline` at every stride and record the score drop.

    Overlapping windows are averaged per pixel. A window larger than the
    object hides all of it at once (a coarse but robust map); a 1x1 window
    is single-pixel ablation (fine but noisy, and blind to features that only
    matter together). The number of forward rows is one per window position
    plus one for the unperturbed input.
    """
    trained = train_shapes(seed=seed)
    image, cls, facts = pick(trained, index)
    counter = ForwardCounter(trained["model"])
    # Occlusion asserts stride <= window: a larger stride would leave pixels
    # that no window ever covers, and they would get no attribution at all.
    stride = min(stride, window)
    with quiet(), one_thread():
        result = attr.Occlusion(counter).attribute(
            image,
            # The window covers (channels, height, width); the strides too.
            sliding_window_shapes=(1, window, window),
            strides=(1, stride, stride),
            baselines=baseline,
            target=cls,
            # Batch 32 perturbed copies per call: fewer calls, same rows.
            perturbations_per_eval=32,
        )
    # Captum rounds the number of shifts up, so the last window may hang over
    # the edge (it is clipped) and the border is never left uncovered.
    positions = (math.ceil((16 - window) / stride) + 1) ** 2
    return {
        "image": image[0, 0],
        "attribution": result[0, 0],
        "stride used": stride,
        "window positions": positions,
        "forward calls": counter.calls,
        "forward rows": counter.rows,
        **facts,
    }


@demo("FeatureAblation: what a feature mask changes")
def feature_ablation(
    index: int = 0, mask: str = "2x2 blocks", baseline: float = 0.0, seed: int = 0
) -> dict[str, Any]:
    """Ablate one group of pixels at a time; every pixel of a group gets its group's score.

    The mask decides the question: single pixels rarely matter alone in a
    16x16 image, while rows or columns line up with the bars the model
    learned. One forward row per feature, plus the original.
    """
    trained = train_shapes(seed=seed)
    image, cls, facts = pick(trained, index)
    groups = feature_mask(mask)
    counter = ForwardCounter(trained["model"])
    with quiet(), one_thread():
        result = attr.FeatureAblation(counter).attribute(
            image,
            baselines=baseline,
            target=cls,
            feature_mask=groups,
            # Up to 64 ablated copies per forward call. With the pixel mask
            # (256 features) that is 4 calls plus one for the original.
            perturbations_per_eval=64,
        )
    return {
        "image": image[0, 0],
        "mask": groups[0, 0],
        "attribution": result[0, 0],
        "features": int(groups.max()) + 1,
        "forward calls": counter.calls,
        "forward rows": counter.rows,
        **facts,
    }


@demo(
    "Six methods on a tabular model: agreement and cost",
    slow=True,
    fast={"n_examples": 4, "n_samples": 40},
)
def tabular_agreement(n_examples: int = 8, n_samples: int = 100, seed: int = 0) -> dict[str, Any]:
    """Attribute the same examples with every perturbation method, plus IG for reference.

    Exact ShapleyValues tries every ordering of the 6 features (720 of them),
    so it is the ground truth the sampling methods estimate: ShapleyValueSampling
    samples orderings, KernelShap samples coalitions and fits a weighted
    linear model, Lime fits a local linear model with a similarity kernel.
    FeatureAblation and FeaturePermutation are cheaper and answer slightly
    different questions (remove one feature from the full input; break a
    feature's link with the label by shuffling it across the batch).
    """
    _require_sklearn()
    t = train_tabular(seed)
    model, x = t["model"], t["x"][:n_examples]
    target = 1
    methods = {
        "FeatureAblation": (attr.FeatureAblation, {"perturbations_per_eval": 6}),
        # Permutation shuffles within the batch, so it needs several examples.
        "FeaturePermutation": (attr.FeaturePermutation, {}),
        "ShapleyValueSampling": (
            attr.ShapleyValueSampling,
            {"n_samples": n_samples // 4, "perturbations_per_eval": 6},
        ),
        "ShapleyValues": (attr.ShapleyValues, {"perturbations_per_eval": 120}),
        "Lime": (attr.Lime, {"n_samples": n_samples, "perturbations_per_eval": 50}),
        "KernelShap": (attr.KernelShap, {"n_samples": n_samples, "perturbations_per_eval": 50}),
    }
    results: dict[str, torch.Tensor] = {}
    rows = []
    with quiet(), one_thread():
        # Lime and KernelShap sample at random through the global generator.
        torch.manual_seed(seed)
        for name, (cls, kwargs) in methods.items():
            counter = ForwardCounter(model)
            start = time.perf_counter()
            results[name] = cls(counter).attribute(x, target=target, **kwargs)
            rows.append(
                {
                    "method": name,
                    "forward calls": counter.calls,
                    "forward rows": counter.rows,
                    "seconds": time.perf_counter() - start,
                }
            )
        start = time.perf_counter()
        x_grad = x.clone().requires_grad_()
        results["IntegratedGradients"] = attr.IntegratedGradients(model).attribute(
            x_grad, target=target
        )
        rows.append(
            {
                "method": "IntegratedGradients",
                "forward calls": "50 steps, with gradients",
                "forward rows": n_examples * 50,
                "seconds": time.perf_counter() - start,
            }
        )
    names = list(results)
    flat = torch.stack([results[n].detach().flatten() for n in names])
    exact = results["ShapleyValues"].detach()
    for row in rows:
        row["mean |error| vs exact Shapley"] = float(
            (results[row["method"]].detach() - exact).abs().mean()
        )
    return {
        "features": list(FEATURES),
        "mean |attribution| per feature": {
            n: dict(zip(FEATURES, results[n].detach().abs().mean(0).tolist(), strict=True))
            for n in names
        },
        "methods": names,
        "correlation": torch.corrcoef(flat),
        "rows": rows,
        "model accuracy": t["accuracy"],
    }


def _surrogates() -> dict[str, Any]:
    """Each surrogate class of captum._utils.models.linear_model, freshly built."""
    lm = linear_models
    return {
        "SkLearnLasso (Lime default)": lambda: lm.SkLearnLasso(alpha=0.01),
        "SkLearnRidge": lambda: lm.SkLearnRidge(alpha=1.0),
        "SkLearnLinearRegression": lambda: lm.SkLearnLinearRegression(),
        # Any sklearn linear estimator by its dotted name under sklearn.
        "SkLearnLinearModel(ElasticNet)": lambda: lm.SkLearnLinearModel(
            "linear_model.ElasticNet", alpha=0.01
        ),
        "SGDLasso": lambda: lm.SGDLasso(),
        "SGDRidge": lambda: lm.SGDRidge(),
    }


@demo("Lime surrogates: the same samples, different linear models")
def lime_surrogates(
    index: int = 0, n_samples: int = 200, mask: str = "4x4 blocks", seed: int = 0
) -> dict[str, Any]:
    """Fit Lime with each surrogate linear model on the same image and superpixels.

    Lime draws `n_samples` random on/off patterns of the superpixels, runs the
    model on each, and fits a weighted linear model from pattern to score; its
    coefficients are the attributions. The scikit-learn surrogates agree with
    each other. The SGD ones (pure torch, no scikit-learn needed) are trained
    with Captum's defaults: SGDLasso and SGDRidge use a regularisation weight
    of 1.0 and stop early, so their coefficients come out shrunk and flatter.
    `representation()` returns the fitted coefficients, one per superpixel.
    """
    trained = train_shapes(seed=seed)
    image, cls, facts = pick(trained, index)
    groups = feature_mask(mask)
    sklearn_gap = missing("lib:sklearn")
    maps, rows = {}, []
    with quiet(), one_thread():
        for name, make in _surrogates().items():
            if name.startswith("SkLearn") and sklearn_gap is not None:
                continue
            surrogate = make()
            counter = ForwardCounter(trained["model"])
            # Same seed for every surrogate: the same perturbation samples.
            torch.manual_seed(seed)
            start = time.perf_counter()
            result = attr.Lime(counter, interpretable_model=surrogate).attribute(
                image,
                target=cls,
                feature_mask=groups,
                n_samples=n_samples,
                perturbations_per_eval=50,
            )
            coefficients = surrogate.representation().flatten()
            maps[name] = result[0, 0]
            # All surrogates implement captum's Model interface (fit and
            # representation); the two families differ in how they fit.
            family = (
                "SGDLinearModel"
                if isinstance(surrogate, linear_models.SGDLinearModel)
                else "SkLearnLinearModel"
            )
            rows.append(
                {
                    "surrogate": name,
                    "family": family,
                    "is a Model": isinstance(surrogate, surrogate_base.Model),
                    "nonzero coefficients": int((coefficients.abs() > 1e-6).sum()),
                    "largest |coefficient|": float(coefficients.abs().max()),
                    "forward rows": counter.rows,
                    "seconds": time.perf_counter() - start,
                }
            )
    out = {"image": image[0, 0], "maps": maps, "rows": rows, **facts}
    if sklearn_gap is not None:
        out["note"] = "scikit-learn is not installed: only the SGD surrogates ran."
    return out


@demo("LimeBase: Lime assembled from its four parts")
def lime_base(
    index: int = 0,
    kernel_width: float = 0.75,
    distance: str = "cosine",
    n_samples: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Build Lime by hand: a sampler, a similarity kernel, a transform and a surrogate.

    The sampler draws on/off vectors over 16 superpixels (the interpretable
    space). `from_interp_rep_transform` turns a vector into an image by
    blanking the "off" superpixels. The similarity kernel weights each sample
    by how close it stays to the original: a narrow kernel makes the fit
    local, a wide one approaches an unweighted average over random masks.
    """
    _require_sklearn()
    trained = train_shapes(seed=seed)
    image, cls, facts = pick(trained, index)
    groups = feature_mask("4x4 blocks")
    n_features = int(groups.max()) + 1

    def perturb(original: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        # Each superpixel is kept with probability one half.
        return torch.randint(0, 2, (1, n_features)).float()

    def to_image(vector: torch.Tensor, original: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        keep = vector[0][groups]  # (1, 1, H, W): each pixel takes its superpixel's bit
        return original * keep

    similarity = lime_module.get_exp_kernel_similarity_function(distance, kernel_width)
    surrogate = linear_models.SkLearnLasso(alpha=0.01)
    lime = attr.LimeBase(
        trained["model"],
        interpretable_model=surrogate,
        similarity_func=similarity,
        perturb_func=perturb,
        # Samples are drawn in the interpretable (on/off) space, so Lime needs
        # the way back to an image, not the way into the vector space.
        perturb_interpretable_space=True,
        from_interp_rep_transform=to_image,
        to_interp_rep_transform=None,
    )
    with quiet(), one_thread():
        torch.manual_seed(seed)
        coefficients = lime.attribute(image, target=cls, n_samples=n_samples)
    per_pixel = coefficients[0][groups][0, 0]
    return {
        "image": image[0, 0],
        "attribution": per_pixel,
        "coefficients (one per superpixel)": coefficients[0].reshape(4, 4),
        "kernel": f"exp(-d^2 / width^2) with {distance} distance, width {kernel_width}",
        **facts,
    }


@demo("Sampling estimates versus exact Shapley values", slow=True, fast={"budgets": (10, 40)})
def shapley_convergence(
    budgets: tuple[int, ...] = (10, 20, 40, 80, 160, 320), n_examples: int = 4, seed: int = 0
) -> dict[str, Any]:
    """Error of ShapleyValueSampling and KernelShap against ShapleyValues, by budget.

    Both estimators converge to the exact values, but they spend the budget
    differently: one ShapleyValueSampling sample is a whole ordering of the
    features (7 rows for 6 features), one KernelShap sample is one coalition
    (1 row). The x axis is therefore forward rows, not samples.
    """
    _require_sklearn()
    t = train_tabular(seed)
    model, x = t["model"], t["x"][:n_examples]
    rows = []
    with quiet(), one_thread():
        exact = attr.ShapleyValues(model).attribute(x, target=1, perturbations_per_eval=120)
        torch.manual_seed(seed)
        for budget in budgets:
            for name in ("ShapleyValueSampling", "KernelShap"):
                counter = ForwardCounter(model)
                if name == "ShapleyValueSampling":
                    # One ordering costs features + 1 rows; match the row budget.
                    estimate = attr.ShapleyValueSampling(counter).attribute(
                        x, target=1, n_samples=max(1, budget // 7), perturbations_per_eval=7
                    )
                else:
                    estimate = attr.KernelShap(counter).attribute(
                        x, target=1, n_samples=budget, perturbations_per_eval=budget
                    )
                rows.append(
                    {
                        "method": name,
                        "budget": budget,
                        "forward rows per example": counter.rows / n_examples,
                        "mean |error|": float((estimate - exact).abs().mean()),
                    }
                )
    return {"rows": rows, "exact": exact, "features": list(FEATURES)}


@demo("KernelShap's coalition sampler")
def kernel_shap_samples(n_features: int = 6, n_draws: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Draw coalitions from KernelShap's sampler and count their sizes.

    The Shapley kernel gives most weight to coalitions that are almost empty
    or almost full, because those isolate single features best. Instead of
    weighting uniform samples, Captum draws the size k with probability
    proportional to (M - 1) / (k (M - k)) and then k features uniformly. The
    first two draws are always the full and the empty coalition, which pin
    the fitted linear model to f(x) and f(baseline).
    """
    model = nn.Linear(n_features, 1)
    k = torch.arange(n_features, dtype=torch.float)
    # The same size distribution KernelShap.attribute builds internally; the
    # generator needs it passed in when called on its own. Size 0 gets
    # probability 0 (the division by zero is overwritten).
    probs = (n_features - 1) / (k * (n_features - k))
    probs[0] = 0.0
    torch.manual_seed(seed)
    generator = attr.KernelShap(model).kernel_shap_perturb_generator(
        torch.zeros(1, n_features),
        num_interp_features=n_features,
        num_select_distribution=torch.distributions.Categorical(probs),
    )
    draws = [next(generator) for _ in range(n_draws)]
    sizes = torch.tensor([int(d.sum()) for d in draws])
    counts = torch.bincount(sizes, minlength=n_features + 1)
    return {
        "coalition size": list(range(n_features + 1)),
        "count": counts.tolist(),
        "first two draws": [draws[0].tolist(), draws[1].tolist()],
        "size probabilities (k = 1 .. M-1)": (probs[1:] / probs.sum()).tolist(),
    }
