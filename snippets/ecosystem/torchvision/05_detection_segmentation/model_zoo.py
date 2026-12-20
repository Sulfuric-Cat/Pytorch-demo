"""The detection and segmentation zoo

From torch-tour torchvision/05, Detection, segmentation and keypoint models. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t05_detection_segmentation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator
from typing import Any

import torch
import torchvision.models as models
import torchvision.models.detection as detection


@contextlib.contextmanager
def seeded(seed: int) -> Iterator[None]:
    """Seed torch's global generator for a block, then restore it.

    v2 transforms draw their random parameters from the global generator and
    take no `generator` argument. `fork_rng` saves and restores its state, so a
    demo is reproducible without changing randomness for anything else.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        yield


def detectors() -> tuple[str, ...]:
    """Every detection builder: boxes, instance masks or keypoints."""
    return (
        "fasterrcnn_mobilenet_v3_large_320_fpn",
        "fasterrcnn_mobilenet_v3_large_fpn",
        "fasterrcnn_resnet50_fpn",
        "fasterrcnn_resnet50_fpn_v2",
        "retinanet_resnet50_fpn",
        "retinanet_resnet50_fpn_v2",
        "fcos_resnet50_fpn",
        "ssd300_vgg16",
        "ssdlite320_mobilenet_v3_large",
        "maskrcnn_resnet50_fpn",
        "maskrcnn_resnet50_fpn_v2",
        "keypointrcnn_resnet50_fpn",
    )


def segmenters() -> tuple[str, ...]:
    """Every semantic-segmentation builder."""
    return (
        "lraspp_mobilenet_v3_large",
        "deeplabv3_mobilenet_v3_large",
        "deeplabv3_resnet50",
        "deeplabv3_resnet101",
        "fcn_resnet50",
        "fcn_resnet101",
    )


def _build_detector(name: str, size: int, keep_all: bool = False) -> torch.nn.Module:
    """A detector with random weights everywhere, resizing inputs to `size`.

    weights_backbone=None matters as much as weights=None: by default the
    builders download an ImageNet backbone. The R-CNN, RetinaNet and FCOS
    families resize every image so its short side is 800 px (min_size) inside
    the model; a small min_size keeps CPU demos fast. SSD models have a fixed size.
    """
    kwargs: dict[str, Any] = {"weights": None, "weights_backbone": None}
    if keep_all:
        # With random weights hardly any score is meaningful; a zero threshold
        # keeps every candidate (up to the per-image limit) so there is
        # always something to draw.
        kwargs["box_score_thresh" if "rcnn" in name else "score_thresh"] = 0.0
    if not name.startswith("ssd"):
        kwargs |= {"min_size": size, "max_size": size}
    if name.startswith("keypointrcnn"):
        # The scene has one object with keypoints: the triangle and its 3 corners.
        kwargs |= {"num_classes": 2, "num_keypoints": 3}
    else:
        kwargs |= {"num_classes": 4}  # background + rectangle, disc, triangle
    return detection.__dict__[name](**kwargs)


def model_zoo(names: tuple[str, ...] = (), size: int = 160) -> list[dict]:
    """Build every model with random weights and run one image through it in eval mode.

    The parameter counts include the randomly initialised backbone; the output
    keys show which heads each model has. Latency depends strongly on the input
    size each model uses internally (`min_size` here, fixed for SSD). An empty
    `names` means every model.
    """
    rows = []
    for name in names or detectors() + segmenters():
        with seeded(0):
            if name in segmenters():
                net = models.get_model(name, weights=None, weights_backbone=None).eval()
                kind = "semantic segmentation"
            else:
                net = _build_detector(name, size).eval()
                kind = (
                    "keypoints"
                    if "keypoint" in name
                    else "instance masks"
                    if "mask" in name
                    else "boxes"
                )
        x = torch.rand(3, size, size)
        # Segmenters take a batch tensor; detectors take a list of 3-D images
        # (which may differ in size) and return a list of dicts.
        start = time.perf_counter()
        with torch.inference_mode():
            out = net(x.unsqueeze(0)) if name in segmenters() else net([x])[0]
        rows.append(
            {
                "model": name,
                "task": kind,
                "params (M)": round(sum(p.numel() for p in net.parameters()) / 1e6, 2),
                "outputs": ", ".join(out),
                "eval ms": round(1000 * (time.perf_counter() - start)),
                "registered": name in models.list_models(),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(model_zoo())
