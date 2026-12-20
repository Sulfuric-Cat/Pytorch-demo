"""Training and inference contracts of a detector

From torch-tour torchvision/05, Detection, segmentation and keypoint models. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t05_detection_segmentation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
import torchvision.models.detection as detection
import torchvision.transforms.v2 as v2
import torchvision.tv_tensors as tv_tensors
import torchvision.utils as utils

# Colors of the three objects in the synthetic scene, and their class labels.
SHAPES = {"rectangle": (220, 40, 40), "disc": (240, 200, 30), "triangle": (150, 60, 200)}


def scene(size: int = 128) -> dict[str, Any]:
    """A synthetic RGB scene with three objects and everything a detector needs.

    Returns the uint8 image (3, size, size) as a `tv_tensors.Image`, one boolean
    mask per object as a `tv_tensors.Mask`, their XYXY boxes, labels 1 to 3 and
    the triangle's three corners as keypoints. A fine checkerboard in the top
    right corner makes resampling artefacts and warps easy to see. Built from
    torch ops only, so no file or download is needed; the other torchvision
    topics reuse it.
    """
    s = size
    ys, xs = torch.meshgrid(torch.arange(s), torch.arange(s), indexing="ij")
    yf, xf = ys.float() / (s - 1), xs.float() / (s - 1)
    image = torch.stack([40 + 60 * yf, 90 + 80 * yf, 160 + 80 * xf]).round()
    # Checkerboard of 2-pixel squares: the highest frequency that survives
    # resampling, so aliasing shows up here first.
    q = s // 8
    board = ((ys // 2 + xs // 2) % 2 == 0) & (ys < 3 * q) & (xs >= 5 * q)
    image[:, board] = 255.0
    image[:, (ys < 3 * q) & (xs >= 5 * q) & ~board] = 20.0

    rect = (ys >= int(4.5 * q)) & (ys < int(7.2 * q)) & (xs >= int(0.6 * q)) & (xs < int(3.2 * q))
    cy, cx, r = 5.6 * q, 5.6 * q, 1.5 * q
    disc = (ys - cy) ** 2 + (xs - cx) ** 2 <= r**2
    # Triangle with corners (x, y): inside when on the same side of all three edges.
    corners = torch.tensor([[1.0 * q, 3.6 * q], [4.2 * q, 3.6 * q], [2.6 * q, 0.6 * q]])
    inside = torch.ones(s, s, dtype=torch.bool)
    for i in range(3):
        (x0, y0), (x1, y1) = corners[i].tolist(), corners[(i + 1) % 3].tolist()
        inside &= (x1 - x0) * (ys - y0) - (y1 - y0) * (xs - x0) <= 0
    masks = torch.stack([rect, disc & ~rect, inside])
    for m, color in zip(masks, SHAPES.values(), strict=True):
        image[:, m] = torch.tensor(color, dtype=torch.float32).view(3, 1)

    boxes = []
    for m in masks:
        yy, xx = torch.nonzero(m, as_tuple=True)
        boxes.append([xx.min(), yy.min(), xx.max() + 1, yy.max() + 1])
    return {
        "image": tv_tensors.Image(image.to(torch.uint8)),
        "masks": tv_tensors.Mask(masks),
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.tensor([1, 2, 3]),
        "names": list(SHAPES),
        "keypoints": corners.unsqueeze(0),
    }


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(detection_io())
