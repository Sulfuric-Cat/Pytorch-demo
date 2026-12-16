"""torchvision/05 · Detection, segmentation and keypoint models.

Detection models in torchvision share one contract: in training mode they take
a list of images plus a list of target dicts and return a dict of losses; in
evaluation mode they take only the images and return one dict of predictions
per image. Segmentation models are plain modules that return a dict of logit
maps. This topic builds every model with random weights (no download), shows
those input and output formats on the synthetic scene, and runs a pretrained
detector only behind the download switch.

Docs: https://docs.pytorch.org/vision/stable/models.html#object-detection-instance-segmentation-and-person-keypoint-detection
      https://docs.pytorch.org/vision/stable/models.html#semantic-segmentation
      https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as nnf

from torch_tour.ecosystem.torchvision.t01_transforms import scene, seeded
from torch_tour.env import Unavailable, optional_import
from torch_tour.registry import Api, Topic, demo

models = optional_import("torchvision.models")
detection = optional_import("torchvision.models.detection")
segmentation = optional_import("torchvision.models.segmentation")
v2 = optional_import("torchvision.transforms.v2")
tv_tensors = optional_import("torchvision.tv_tensors")
utils = optional_import("torchvision.utils")

_D = "torchvision.models.detection"
_S = "torchvision.models.segmentation"

TOPIC = Topic(
    id="torchvision/05",
    title="Detection, segmentation and keypoint models",
    summary=(
        "Every detection, instance-segmentation, keypoint and semantic-segmentation model "
        "built with random weights: the training contract (images + targets -> losses), "
        "the inference contract (images -> boxes, labels, scores, masks, keypoints), the "
        "built-in resize and normalisation, and a pretrained SSDLite behind a download switch."
    ),
    requires=("lib:torchvision",),
    apis=(
        Api(f"{_D}.fasterrcnn_mobilenet_v3_large_320_fpn"),
        Api(f"{_D}.fasterrcnn_mobilenet_v3_large_fpn"),
        Api(f"{_D}.fasterrcnn_resnet50_fpn"),
        Api(f"{_D}.fasterrcnn_resnet50_fpn_v2"),
        Api(f"{_D}.retinanet_resnet50_fpn"),
        Api(f"{_D}.retinanet_resnet50_fpn_v2"),
        Api(f"{_D}.fcos_resnet50_fpn"),
        Api(f"{_D}.ssd300_vgg16"),
        Api(f"{_D}.ssdlite320_mobilenet_v3_large"),
        Api(f"{_D}.maskrcnn_resnet50_fpn"),
        Api(f"{_D}.maskrcnn_resnet50_fpn_v2"),
        Api(f"{_D}.keypointrcnn_resnet50_fpn"),
        Api(f"{_D}.SSDLite320_MobileNet_V3_Large_Weights"),
        Api(f"{_S}.deeplabv3_mobilenet_v3_large"),
        Api(f"{_S}.deeplabv3_resnet50"),
        Api(f"{_S}.deeplabv3_resnet101"),
        Api(f"{_S}.fcn_resnet50"),
        Api(f"{_S}.fcn_resnet101"),
        Api(f"{_S}.lraspp_mobilenet_v3_large"),
        Api("torchvision.models.get_model"),
        Api("torchvision.models.list_models"),
        Api("torchvision.utils.draw_bounding_boxes"),
        Api("torchvision.utils.draw_segmentation_masks"),
        Api("torchvision.utils.draw_keypoints"),
    ),
    docs=(
        "https://docs.pytorch.org/vision/stable/models.html#object-detection-instance-segmentation-and-person-keypoint-detection",
        "https://docs.pytorch.org/vision/stable/models.html#semantic-segmentation",
        "https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html",
    ),
)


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


def _targets(name: str, size: int) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    """Two training images (the scene and its mirror image) with their targets.

    Two, not one: the mobile backbones use batch norm, which cannot compute
    batch statistics from a single 1x1 feature map in training mode.
    """
    sc = scene(size)
    canvas = (size, size)
    image = sc["image"].float() / 255
    if name.startswith("keypointrcnn"):
        # One instance (the triangle, label 1) with visibility 1 on every corner.
        target = {
            "boxes": tv_tensors.BoundingBoxes(sc["boxes"][2:], format="XYXY", canvas_size=canvas),
            "labels": torch.tensor([1]),
            "keypoints": tv_tensors.KeyPoints(sc["keypoints"], canvas_size=canvas),
        }
    else:
        target = {
            "boxes": tv_tensors.BoundingBoxes(sc["boxes"], format="XYXY", canvas_size=canvas),
            "labels": sc["labels"],
            "masks": tv_tensors.Mask(sc["masks"].to(torch.uint8)),
        }
    # A v2 flip on the whole (image, target) pair moves boxes, masks and keypoints.
    flipped_image, flipped = v2.RandomHorizontalFlip(p=1.0)(tv_tensors.Image(image), target)
    out = []
    for t in (target, flipped):
        plain = {k: v.as_subclass(torch.Tensor) for k, v in t.items()}
        if "keypoints" in plain:
            # The model wants (instances, K, 3): x, y and a visibility flag.
            plain["keypoints"] = torch.cat([plain["keypoints"], torch.ones(1, 3, 1)], dim=-1)
        out.append(plain)
    return [image, flipped_image.as_subclass(torch.Tensor)], out


@demo(
    "Training and inference contracts of a detector",
    slow=True,
    fast={"size": 96},
)
def detection_io(
    model: str = "fasterrcnn_mobilenet_v3_large_320_fpn", size: int = 160, seed: int = 0
) -> dict[str, Any]:
    """Call one detector in train mode and in eval mode on the synthetic scene.

    train(): `model(images, targets)` returns a dict of losses, to be summed and
    back-propagated; the model needs targets because it matches anchors or
    proposals to ground truth inside. eval(): `model(images)` returns per image
    boxes (XYXY, in the input's pixel coordinates), labels and scores, plus masks
    or keypoints for those heads. With random weights the predictions are noise.
    """
    with seeded(seed):
        net = _build_detector(model, size, keep_all=True)
        images, targets = _targets(model, size)
        net.train()
        losses = net(images, targets)
        net.eval()
        with torch.inference_mode():
            predictions = net(images[:1])[0]
    image = scene(size)["image"]
    # Show the five highest-scoring predictions; random weights give near-equal scores.
    top = predictions["scores"].argsort(descending=True)[:5]
    drawn = utils.draw_bounding_boxes(image, predictions["boxes"][top], colors="white", width=2)
    if "masks" in predictions and len(top):
        drawn = utils.draw_segmentation_masks(drawn, predictions["masks"][top, 0] > 0.5, 0.4)
    if "keypoints" in predictions and len(top):
        drawn = utils.draw_keypoints(drawn, predictions["keypoints"][top, :, :2], colors="black")
    return {
        "losses (train mode)": {k: round(v.item(), 4) for k, v in losses.items()},
        "total loss": round(sum(v.item() for v in losses.values()), 4),
        "predictions (eval mode)": {k: str(tuple(v.shape)) for k, v in predictions.items()},
        "drawn": drawn,
        "inside transform": repr(net.transform).replace("\n", " "),
        "parameters": sum(p.numel() for p in net.parameters()),
    }


@demo("Semantic segmentation outputs", slow=True, fast={"size": 64})
def segmentation_io(
    model: str = "lraspp_mobilenet_v3_large", aux_loss: bool = False, size: int = 128
) -> dict[str, Any]:
    """Segmentation models return a dict: "out" and, with aux_loss, "aux".

    The logits have one channel per class at the input resolution (the models
    upsample internally). Unlike detectors they compute no loss: use
    cross-entropy against an integer label map, adding 0.5 times the aux loss
    as the reference training recipe does. LRASPP has no auxiliary head.
    """
    kwargs: dict[str, Any] = {"weights": None, "weights_backbone": None, "num_classes": 4}
    # LRASPP's builder rejects aux_loss, so it is only passed to FCN and DeepLabV3.
    if not model.startswith("lraspp"):
        kwargs["aux_loss"] = aux_loss
    with seeded(0):
        net = segmentation.__dict__[model](**kwargs).eval()
    sc = scene(size)
    x = (sc["image"].float() / 255).unsqueeze(0)
    labels = (sc["masks"].long() * torch.tensor([1, 2, 3]).view(3, 1, 1)).amax(0, keepdim=True)
    with torch.inference_mode():
        out = net(x)
    loss = nnf.cross_entropy(out["out"], labels)
    if "aux" in out:
        loss = loss + 0.5 * nnf.cross_entropy(out["aux"], labels)
    return {
        "output keys": list(out),
        "shapes": {k: str(tuple(v.shape)) for k, v in out.items()},
        "loss on the scene labels": round(float(loss), 4),
        "label map": labels[0],
        "predicted classes (random weights)": out["out"].argmax(1)[0],
        "parameters": sum(p.numel() for p in net.parameters()),
    }


@demo(
    "The detection and segmentation zoo",
    slow=True,
    fast={"names": ("ssdlite320_mobilenet_v3_large", "lraspp_mobilenet_v3_large"), "size": 96},
)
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


@demo("Pretrained SSDLite (downloads weights)", slow=True)
def pretrained_detection(download: bool = False, threshold: float = 0.2) -> dict[str, Any]:
    """Detect objects with COCO-trained SSDLite weights.

    The scene contains no COCO objects, so expect few or no confident boxes;
    the point is the full pipeline: weights -> preprocessing -> model ->
    filtered predictions -> category names from the weights' metadata.
    """
    weights = detection.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    if not download:
        raise Unavailable(
            f"This downloads {weights.meta['_file_size']:.1f} MB of COCO weights for SSDLite.",
            "Switch 'download' on to fetch them into the torch hub cache.",
        )
    net = detection.ssdlite320_mobilenet_v3_large(weights=weights).eval()
    image = scene(320)["image"]
    # The weights' preprocessing only converts to float in [0, 1]; resizing and
    # normalisation happen inside the model.
    with torch.inference_mode():
        pred = net([weights.transforms()(image)])[0]
    keep = pred["scores"] >= threshold
    names = [weights.meta["categories"][int(i)] for i in pred["labels"][keep]]
    # draw_bounding_boxes warns when given no box, so only draw when there are some.
    drawn = (
        utils.draw_bounding_boxes(image, pred["boxes"][keep], labels=names, colors="white", width=2)
        if keep.any()
        else image
    )
    return {
        "drawn": drawn,
        "detections above threshold": [
            {"category": n, "score": round(float(s), 3)}
            for n, s in zip(names, pred["scores"][keep], strict=True)
        ],
        "best score overall": round(float(pred["scores"].max()), 3),
    }
