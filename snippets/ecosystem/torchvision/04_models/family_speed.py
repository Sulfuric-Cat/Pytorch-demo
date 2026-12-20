"""One model per family: parameters and speed

From torch-tour torchvision/04, Classification models and the weights API. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t04_models.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import torch
import torchvision.models as models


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(family_speed())
