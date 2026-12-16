"""torchvision/04 · Classification models and the weights API.

torchvision ships about eighty classification architectures, each with a
builder function and a weights enum that records where the pretrained file
lives, how it was trained, how accurate it is and which preprocessing it
expects. This topic walks the registry (`list_models`, `get_model`,
`get_model_weights`, `get_weight`), reads the metadata without downloading
anything, builds one small model per family with random weights to compare
size and speed, and runs a pretrained model only when you switch downloads on.

Docs: https://docs.pytorch.org/vision/stable/models.html
      https://docs.pytorch.org/vision/stable/models.html#general-information-on-pre-trained-weights
"""

from __future__ import annotations

import inspect
import time
import warnings
from typing import Any

import torch

from torch_tour.ecosystem.torchvision.t01_transforms import scene
from torch_tour.env import Unavailable, optional_import
from torch_tour.registry import Api, Topic, demo

models = optional_import("torchvision.models")

_M = "torchvision.models"


def family_table() -> dict[str, str]:
    """One representative builder per family (its smallest member), with the name
    of its weights enum, which is what the builder's `weights=` argument takes."""
    return {
        "alexnet": "AlexNet_Weights",
        "convnext_tiny": "ConvNeXt_Tiny_Weights",
        "densenet121": "DenseNet121_Weights",
        "efficientnet_b0": "EfficientNet_B0_Weights",
        "efficientnet_v2_s": "EfficientNet_V2_S_Weights",
        "googlenet": "GoogLeNet_Weights",
        "inception_v3": "Inception_V3_Weights",
        "maxvit_t": "MaxVit_T_Weights",
        "mnasnet0_5": "MNASNet0_5_Weights",
        "mobilenet_v2": "MobileNet_V2_Weights",
        "mobilenet_v3_small": "MobileNet_V3_Small_Weights",
        "regnet_x_400mf": "RegNet_X_400MF_Weights",
        "regnet_y_400mf": "RegNet_Y_400MF_Weights",
        "resnet18": "ResNet18_Weights",
        "resnext50_32x4d": "ResNeXt50_32X4D_Weights",
        "shufflenet_v2_x0_5": "ShuffleNet_V2_X0_5_Weights",
        "squeezenet1_1": "SqueezeNet1_1_Weights",
        "swin_t": "Swin_T_Weights",
        "swin_v2_t": "Swin_V2_T_Weights",
        "vgg11": "VGG11_Weights",
        "vit_b_32": "ViT_B_32_Weights",
        "wide_resnet50_2": "Wide_ResNet50_2_Weights",
    }


TOPIC = Topic(
    id="torchvision/04",
    title="Classification models and the weights API",
    summary=(
        "The model registry and the weights API (list_models, get_model, get_model_builder, "
        "get_model_weights, get_weight, weight enums with their metadata and preprocessing), "
        "a metadata table of every classification model, one model per family built with "
        "random weights and timed, and pretrained inference behind a download switch."
    ),
    requires=("lib:torchvision",),
    apis=(
        Api(f"{_M}.list_models"),
        Api(f"{_M}.get_model"),
        Api(f"{_M}.get_model_builder"),
        Api(f"{_M}.get_model_weights"),
        Api(f"{_M}.get_weight"),
        *(Api(f"{_M}.{name}") for name in family_table()),
        *(Api(f"{_M}.{enum}") for enum in family_table().values()),
    ),
    docs=(
        "https://docs.pytorch.org/vision/stable/models.html",
        "https://docs.pytorch.org/vision/stable/models.html#classification",
    ),
)


@demo("The model registry")
def registry(module: str = "classification", include: str = "", exclude: str = "") -> dict:
    """`list_models` lists builder names, filtered by sub-package and glob patterns.

    Every builder is registered under its function name, so `get_model(name)`
    and `get_model_builder(name)` work from a string, which is what config files
    and command-line tools need.
    """
    modules = {
        "classification": models,
        "detection": models.detection,
        "segmentation": models.segmentation,
        "video": models.video,
        "optical_flow": models.optical_flow,
    }
    names = models.list_models(
        module=modules[module], include=include or None, exclude=exclude or None
    )
    counts = {k: len(models.list_models(module=m)) for k, m in modules.items()}
    # The quantized models are registered too, but they are built on the
    # deprecated torch.ao.quantization (coverage.md, Excluded); torchao replaces them.
    counts["quantization (excluded)"] = len(models.list_models(module=models.quantization))
    builder = models.get_model_builder(names[0]) if names else None
    return {
        "names": names,
        "models per sub-package": counts,
        "all registered": len(models.list_models()),
        "first builder": f"{builder.__module__}.{builder.__name__}" if builder else None,
        "its signature": str(inspect.signature(builder)) if builder else None,
    }


@demo("Weights enums: metadata and preprocessing")
def weights_api(model: str = "resnet50") -> dict[str, Any]:
    """Read a model's weights enum: one member per pretrained checkpoint.

    The metadata says how accurate each checkpoint is, how many parameters and
    GFLOPS the model has and how big the file is, all without a download.
    `transforms()` returns the exact preprocessing used in training, which is
    the safest way to feed the model (wrong resize or normalisation costs
    accuracy silently).
    """
    enum = models.get_model_weights(model)
    rows = []
    for w in enum:
        metrics = next(iter(w.meta.get("_metrics", {}).values()), {})
        rows.append(
            {
                "member": str(w),
                "acc@1": metrics.get("acc@1"),
                "acc@5": metrics.get("acc@5"),
                "GFLOPS": w.meta.get("_ops"),
                "file MB": w.meta.get("_file_size"),
                "default": w == enum.DEFAULT,
            }
        )
    default = enum.DEFAULT
    preprocess = default.transforms()
    img = scene(160)["image"]
    # The preset accepts uint8 images and returns normalised float tensors.
    ready = preprocess(img)
    by_string = models.get_weight(f"{enum.__name__}.DEFAULT")
    return {
        "enum": enum.__name__,
        "checkpoints": rows,
        "DEFAULT": str(default),
        "get_weight('<Enum>.DEFAULT') is DEFAULT": by_string is default,
        "url": default.url,
        "num_params": default.meta["num_params"],
        "min_size": default.meta["min_size"],
        "categories": len(default.meta["categories"]),
        "first categories": default.meta["categories"][:5],
        "preprocessing": repr(preprocess),
        "input shape -> preprocessed shape": (tuple(img.shape), tuple(ready.shape)),
        "preprocessed mean, std": (round(float(ready.mean()), 3), round(float(ready.std()), 3)),
    }


@demo("Every classification model from its metadata")
def metadata_table() -> list[dict[str, Any]]:
    """Size, cost and accuracy of every classification model, without building one.

    The weights enums carry the numbers from the docs' tables, so the whole zoo
    can be compared in milliseconds. Models without pretrained weights would
    have no row; all classification builders have at least one checkpoint.
    """
    rows = []
    # module=models restricts the list to the classification builders; the
    # detection, segmentation and video ones live in sub-packages.
    for name in models.list_models(module=models):
        default = models.get_model_weights(name).DEFAULT
        metrics = next(iter(default.meta.get("_metrics", {}).values()), {})
        rows.append(
            {
                "model": name,
                "params (M)": round(default.meta["num_params"] / 1e6, 2),
                "GFLOPS": default.meta.get("_ops"),
                "acc@1": metrics.get("acc@1"),
                "file MB": default.meta.get("_file_size"),
                "crop size": default.transforms().crop_size[0],
            }
        )
    return rows


def _build(name: str) -> torch.nn.Module:
    kwargs: dict[str, Any] = {}
    if name in ("googlenet", "inception_v3"):
        # Their legacy initialisation (scipy truncated normal) is slow and warns
        # that the default will change; init_weights=False uses PyTorch's own.
        kwargs["init_weights"] = False
    if name == "googlenet":
        # With random weights GoogLeNet keeps its two auxiliary classifiers; its
        # metadata counts the model without them (as loaded with weights).
        kwargs["aux_logits"] = False
    return models.get_model(name, weights=None, **kwargs).eval()


@demo(
    "One model per family: parameters and speed",
    slow=True,
    fast={"families": ("mobilenet_v3_small", "resnet18"), "size": 64, "repeats": 1},
)
def family_speed(
    families: tuple[str, ...] = tuple(family_table()), size: int = 128, repeats: int = 3
) -> list[dict[str, Any]]:
    """Build each family's smallest model with `weights=None` and time a forward pass.

    Random weights cost no download and give the same speed as trained ones.
    Parameter counts are checked against the weights metadata. Models with a
    fixed input size (ViT, MaxViT, Swin) or a minimum size (Inception) get their
    own size, recorded in the table, so the latencies are not all comparable.
    """
    rows = []
    for name in families:
        meta = models.get_model_weights(name).DEFAULT.meta
        side = max(size, *meta["min_size"])
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model = _build(name)
        built = time.perf_counter() - start
        x = torch.rand(1, 3, side, side)
        with torch.inference_mode():
            model(x)  # warm-up: the first call allocates and picks kernels
            start = time.perf_counter()
            for _ in range(repeats):
                logits = model(x)
            latency = (time.perf_counter() - start) / repeats
        params = sum(p.numel() for p in model.parameters())
        rows.append(
            {
                "model": name,
                "input": side,
                "params (M)": round(params / 1e6, 2),
                "matches metadata": params == meta["num_params"],
                "build s": round(built, 2),
                "latency ms": round(1000 * latency, 1),
                "output": str(tuple(logits.shape)),
            }
        )
    return rows


@demo("Pretrained inference (downloads weights)", slow=True)
def pretrained_inference(model: str = "mobilenet_v3_small", download: bool = False) -> dict:
    """Classify the synthetic scene with real ImageNet weights.

    `weights=DEFAULT` downloads the checkpoint into the torch hub cache
    (`TORCH_HOME`, by default ~/.cache/torch) once. The scene is not an ImageNet
    photo, so the labels are guesses; the point is the pipeline: weights ->
    `transforms()` -> model -> softmax -> `meta["categories"]`.
    """
    weights = models.get_model_weights(model).DEFAULT
    if not download:
        raise Unavailable(
            f"This downloads {weights.meta['_file_size']:.1f} MB of weights for {model}.",
            "Switch 'download' on to fetch them into the torch hub cache.",
        )
    # eval() matters: batch norm would otherwise use the statistics of this one
    # image, and dropout would drop activations.
    net = models.get_model(model, weights=weights).eval()
    batch = weights.transforms()(scene(224)["image"]).unsqueeze(0)
    with torch.inference_mode():
        probs = net(batch).softmax(-1)[0]
    top = probs.topk(5)
    return {
        "weights": str(weights),
        "top-5": [
            {"category": weights.meta["categories"][i], "probability": round(float(p), 4)}
            for p, i in zip(top.values, top.indices, strict=True)
        ],
    }
