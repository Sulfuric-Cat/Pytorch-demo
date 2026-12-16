"""captum/04 · Layer and neuron attribution.

Input attributions say which pixels mattered. Layer attributions ask the
same question one level up: which channels and positions of a hidden layer
carried the decision (Grad-CAM is the famous example). Neuron attributions
turn it around and explain a single hidden unit in terms of the input,
which shows what that unit has learned to detect. Both families wrap the
same algorithms as captum/01 and captum/02, applied at a chosen layer.

Docs: https://captum.ai/api/layer.html
      https://captum.ai/api/neuron.html
      https://captum.ai/api/base_classes.html
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from typing import Any

import torch

from torch_tour.ecosystem.captum.t01_gradient_attribution import (
    CLASSES,
    ShapesCNN,
    one_thread,
    pick,
    quiet,
    train_shapes,
)
from torch_tour.ecosystem.captum.t02_perturbation import feature_mask
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

attr = optional_import("captum.attr")

TOPIC = Topic(
    id="captum/04",
    title="Layer and neuron attribution",
    summary=(
        "Every layer method (Grad-CAM, conductance, layer IG, activations, internal influence, "
        "layer DeepLift, GradientShap, gradient x activation, layer LRP, layer ablation and "
        "permutation) and every neuron method of Captum on a small CNN, with Grad-CAM "
        "upsampled by LayerAttribution.interpolate and the completeness checks that hold."
    ),
    requires=("lib:captum",),
    apis=(
        Api("captum.attr.LayerAttribution"),
        Api("captum.attr.LayerAttribution.interpolate"),
        Api("captum.attr.LayerGradCam"),
        Api("captum.attr.LayerGradCam.attribute"),
        Api("captum.attr.LayerConductance"),
        Api("captum.attr.LayerConductance.has_convergence_delta"),
        Api("captum.attr.LayerIntegratedGradients"),
        Api("captum.attr.LayerIntegratedGradients.attribute"),
        Api("captum.attr.LayerActivation"),
        Api("captum.attr.InternalInfluence"),
        Api("captum.attr.LayerDeepLift"),
        Api("captum.attr.LayerDeepLiftShap"),
        Api("captum.attr.LayerGradientShap"),
        Api("captum.attr.LayerGradientXActivation"),
        Api("captum.attr.LayerLRP"),
        Api("captum.attr.LayerFeatureAblation"),
        Api("captum.attr.LayerFeaturePermutation"),
        Api("captum.attr.NeuronAttribution"),
        Api("captum.attr.NeuronConductance"),
        Api("captum.attr.NeuronGradient"),
        Api("captum.attr.NeuronIntegratedGradients"),
        Api("captum.attr.NeuronDeepLift"),
        Api("captum.attr.NeuronDeepLiftShap"),
        Api("captum.attr.NeuronGradientShap"),
        Api("captum.attr.NeuronGuidedBackprop"),
        Api("captum.attr.NeuronDeconvolution"),
        Api("captum.attr.NeuronFeatureAblation"),
        Api("captum.attr.NeuronFeatureAblation.attribute"),
    ),
    docs=(
        "https://captum.ai/api/layer.html",
        "https://captum.ai/api/neuron.html",
        "https://arxiv.org/abs/1610.02391",
        "https://arxiv.org/abs/1805.12233",
    ),
)

# LayerLRP needs a layer with a propagation rule; ReLU modules have none, so
# the gallery offers the two convolutions.
LAYERS = ("conv1", "conv2")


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


@demo("Every layer method at one layer")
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


@demo("Grad-CAM for each class, upsampled with LayerAttribution.interpolate")
def grad_cam(
    index: int = 0, layer: str = "conv2", relu: bool = True, mode: str = "bilinear", seed: int = 0
) -> dict[str, Any]:
    """Grad-CAM: weight each channel by its mean gradient, sum, optionally ReLU.

    The map has the layer's resolution (8x8 after the pool for conv2), so it
    is upsampled to the image with `LayerAttribution.interpolate`. With
    `relu_attributions=True` only evidence *for* the class remains, which is
    the original Grad-CAM; without it, the blue areas speak against the class.
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]
    image, _, facts = pick(trained, index)
    cam = attr.LayerGradCam(model, getattr(model, layer))
    coarse, upsampled = {}, {}
    with quiet(), one_thread():
        for cls, name in enumerate(CLASSES):
            result = cam.attribute(image, target=cls, relu_attributions=relu).detach()
            coarse[name] = result[0, 0]
            # interpolate is a static helper: (N, C, h, w) -> (N, C, H, W).
            upsampled[name] = attr.LayerAttribution.interpolate(
                result, image.shape[-2:], interpolate_mode=mode
            )[0, 0]
    return {
        "image": image[0, 0],
        "coarse": coarse,
        "upsampled": upsampled,
        "coarse shape": tuple(next(iter(coarse.values())).shape),
        **facts,
    }


@demo("Completeness at a hidden layer: conductance and layer IG")
def layer_completeness(index: int = 0, n_steps: int = 50, seed: int = 0) -> dict[str, Any]:
    """Layer conductance and layer IG both split F(x) - F(baseline) over a layer's units.

    Conductance is the flow of Integrated Gradients through each hidden unit;
    summed over a layer it is the input IG total. Layer IG instead integrates
    along a straight line in the layer's own space. Their per-unit values
    differ, their totals do not, and both report a convergence delta. The
    same holds at any layer that every path from input to output crosses.
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]
    image, cls, facts = pick(trained, index)
    baseline = torch.zeros_like(image)
    rows = []
    with quiet(), one_thread():
        # The quantity every method below must split up.
        with torch.no_grad():
            gap = float(model(image)[0, cls] - model(baseline)[0, cls])
        for layer in ("conv1", "conv2"):
            module = getattr(model, layer)
            conductance = attr.LayerConductance(model, module)
            cond, cond_delta = conductance.attribute(
                image,
                baselines=baseline,
                target=cls,
                n_steps=n_steps,
                return_convergence_delta=True,
            )
            lig, lig_delta = attr.LayerIntegratedGradients(model, module).attribute(
                image,
                baselines=baseline,
                target=cls,
                n_steps=n_steps,
                return_convergence_delta=True,
            )
            rows.append(
                {
                    "layer": layer,
                    "F(x) - F(baseline)": gap,
                    "conductance total": float(cond.sum()),
                    "conductance delta": float(cond_delta),
                    "layer IG total": float(lig.sum()),
                    "layer IG delta": float(lig_delta),
                    "per-unit correlation": float(
                        torch.corrcoef(torch.stack([cond.flatten(), lig.flatten()]))[0, 1]
                    ),
                    "has_convergence_delta()": conductance.has_convergence_delta(),
                }
            )
        input_ig = attr.IntegratedGradients(model).attribute(
            image, baselines=baseline, target=cls, n_steps=n_steps
        )
    return {"rows": rows, "input IG total": float(input_ig.sum()), **facts}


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


@demo("Every neuron method for one unit of conv2")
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
