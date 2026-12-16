"""torchvision/03 · TVTensors: boxes, masks, keypoints and video.

A detection or segmentation sample is more than an image: boxes, masks and
keypoints must move with every crop, flip and rotation. TVTensors are tensor
subclasses that tell v2 transforms what each tensor is (and carry metadata such
as box format and canvas size), so one call transforms all of them consistently.
This topic shows the types, the box formats including the rotated ones, the
detection-specific transforms and the clean-up steps that keep labels in sync.

Docs: https://docs.pytorch.org/vision/stable/tv_tensors.html
      https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_tv_tensors.html
      https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_e2e.html
      https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_rotated_box_transforms.html
"""

from __future__ import annotations

from typing import Any

import torch

from torch_tour.data import moving_square_video
from torch_tour.ecosystem.torchvision.t01_transforms import scene, seeded
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

tv_tensors = optional_import("torchvision.tv_tensors")
v2 = optional_import("torchvision.transforms.v2")
F = optional_import("torchvision.transforms.v2.functional")
utils = optional_import("torchvision.utils")

_V2 = "torchvision.transforms.v2"
_TV = "torchvision.tv_tensors"

TOPIC = Topic(
    id="torchvision/03",
    title="TVTensors: boxes, masks, keypoints and video",
    summary=(
        "The TVTensor types and their metadata, when operations keep or drop the type "
        "(set_return_type, wrap), every bounding-box format including the rotated ones, "
        "detection transforms that move boxes, masks and keypoints together, the clamp and "
        "sanitize steps, and temporal subsampling of a video."
    ),
    requires=("lib:torchvision",),
    apis=(
        Api(f"{_TV}.TVTensor"),
        Api(f"{_TV}.Image"),
        Api(f"{_TV}.Video"),
        Api(f"{_TV}.Mask"),
        Api(f"{_TV}.BoundingBoxes"),
        Api(f"{_TV}.BoundingBoxFormat"),
        Api(f"{_TV}.KeyPoints", stability="beta"),
        Api(f"{_TV}.wrap"),
        Api(f"{_TV}.set_return_type"),
        Api(f"{_V2}.ConvertBoundingBoxFormat"),
        Api(f"{_V2}.ClampBoundingBoxes"),
        Api(f"{_V2}.SanitizeBoundingBoxes"),
        Api(f"{_V2}.ClampKeyPoints", stability="beta"),
        Api(f"{_V2}.SanitizeKeyPoints", stability="beta"),
        Api(f"{_V2}.RandomIoUCrop"),
        Api(f"{_V2}.RandomZoomOut"),
        Api(f"{_V2}.RandomPhotometricDistort"),
        Api(f"{_V2}.RandomHorizontalFlip"),
        Api(f"{_V2}.RandomRotation"),
        Api(f"{_V2}.RandomResizedCrop"),
        Api(f"{_V2}.UniformTemporalSubsample"),
        Api(f"{_V2}.get_bounding_boxes"),
        Api(f"{_V2}.get_keypoints", stability="beta"),
        Api(f"{_V2}.functional.convert_bounding_box_format"),
        Api(f"{_V2}.functional.clamp_bounding_boxes"),
        Api(f"{_V2}.functional.clamp_keypoints", stability="beta"),
        Api(f"{_V2}.functional.sanitize_bounding_boxes"),
        Api(f"{_V2}.functional.sanitize_keypoints", stability="beta"),
        Api(f"{_V2}.functional.affine"),
        Api(f"{_V2}.functional.uniform_temporal_subsample"),
        Api("torchvision.utils.draw_bounding_boxes"),
        Api("torchvision.utils.draw_segmentation_masks"),
        Api("torchvision.utils.draw_keypoints"),
    ),
    docs=(
        "https://docs.pytorch.org/vision/stable/tv_tensors.html",
        "https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_tv_tensors.html",
        "https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_e2e.html",
        "https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_rotated_box_transforms.html",
    ),
)

_COLORS = ["#E69F00", "#56B4E9", "#F0E442", "#FFFFFF", "#CC79A7"]


def _draw(sample: dict[str, Any]) -> torch.Tensor:
    """Image with masks, boxes and keypoints drawn on top, for before/after views."""
    out = sample["image"]
    if "masks" in sample and len(sample["masks"]):
        out = utils.draw_segmentation_masks(
            out, sample["masks"].bool(), alpha=0.35, colors=_COLORS[: len(sample["masks"])]
        )
    if len(sample["boxes"]):
        out = utils.draw_bounding_boxes(out, sample["boxes"], colors="white", width=2)
    if "keypoints" in sample and sample["keypoints"].numel():
        out = utils.draw_keypoints(
            out, sample["keypoints"].reshape(1, -1, 2), colors="black", radius=3
        )
    return out


@demo("The TVTensor types and when they stay TVTensors")
def tv_tensor_basics() -> dict[str, Any]:
    """Create each TVTensor and watch which operations keep the subclass.

    Most tensor operations return a plain `torch.Tensor`, on purpose: `boxes * 2`
    has no reliable canvas size any more, so the metadata cannot be trusted.
    `wrap(..., like=...)` re-attaches it when you know it is right, and
    `set_return_type("TVTensor")` keeps the subclass inside a block.
    """
    sc = scene(64)
    canvas = (64, 64)
    objects = {
        "Image": tv_tensors.Image(sc["image"]),
        "Video": tv_tensors.Video(torch.zeros(4, 3, 8, 8, dtype=torch.uint8)),
        "Mask": tv_tensors.Mask(sc["masks"]),
        "BoundingBoxes": tv_tensors.BoundingBoxes(sc["boxes"], format="XYXY", canvas_size=canvas),
        "KeyPoints": tv_tensors.KeyPoints(sc["keypoints"], canvas_size=canvas),
        # A 2-D tensor becomes (1, H, W): Image always has a channel dimension.
        "Image from (H, W)": tv_tensors.Image(torch.zeros(5, 7)),
    }
    rows = []
    for name, t in objects.items():
        meta = {
            k: str(getattr(t, k))
            for k in ("format", "canvas_size", "clamping_mode")
            if hasattr(t, k)
        }
        rows.append(
            {
                "name": name,
                "class": type(t).__name__,
                "shape": str(tuple(t.shape)),
                "dtype": str(t.dtype).replace("torch.", ""),
                "is a TVTensor": isinstance(t, tv_tensors.TVTensor),
                "metadata": ", ".join(f"{k}={v}" for k, v in meta.items()),
            }
        )

    img, boxes = objects["Image"], objects["BoundingBoxes"]
    with tv_tensors.set_return_type("TVTensor"):
        kept = type(img + 1).__name__
    wrapped = tv_tensors.wrap(boxes.as_subclass(torch.Tensor) + 4, like=boxes)
    ops = {
        "img + 1": type(img + 1).__name__,
        "img + 1 inside set_return_type('TVTensor')": kept,
        "img.clone()": type(img.clone()).__name__,
        "img.to(torch.float32)": type(img.to(torch.float32)).__name__,
        "img.float()": type(img.float()).__name__,
        "boxes * 2": type(boxes * 2).__name__,
        "wrap(tensor, like=boxes)": f"{type(wrapped).__name__}, canvas_size={wrapped.canvas_size}",
    }
    return {"types": rows, "operations": ops}


@demo("Bounding-box formats, including rotated boxes")
def box_formats(angle: float = 30.0) -> dict[str, Any]:
    """One box written in every `BoundingBoxFormat`, converted back and forth.

    XYXY (corners), XYWH (corner and size) and CXCYWH (centre and size) describe
    the same axis-aligned box. The rotated formats (beta) add an angle in degrees,
    counter-clockwise, or list all four corners (XYXYXYXY). Conversion between
    rotated and axis-aligned formats raises, because it would lose information.
    """
    canvas = (96, 96)
    axis = tv_tensors.BoundingBoxes([[24.0, 30.0, 72.0, 62.0]], format="XYXY", canvas_size=canvas)
    rows = []
    for fmt in ("XYXY", "XYWH", "CXCYWH"):
        converted = v2.ConvertBoundingBoxFormat(fmt)(axis)
        rows.append(
            {
                "format": fmt,
                "values": [round(v, 2) for v in converted[0].tolist()],
                "back to XYXY equals": bool(
                    torch.allclose(
                        F.convert_bounding_box_format(converted, new_format="XYXY"), axis
                    )
                ),
            }
        )
    rotated = tv_tensors.BoundingBoxes(
        [[48.0, 46.0, 48.0, 32.0, angle]], format="CXCYWHR", canvas_size=canvas
    )
    for fmt in ("CXCYWHR", "XYWHR", "XYXYXYXY"):
        converted = F.convert_bounding_box_format(rotated, new_format=fmt)
        rows.append(
            {
                "format": f"{fmt} (rotated, beta)",
                "values": [round(v, 2) for v in converted[0].tolist()],
                "back to XYXY equals": None,
            }
        )
    try:
        F.convert_bounding_box_format(rotated, new_format="XYXY")
        error = "no error"
    except ValueError as err:
        error = str(err)
    image = torch.full((3, *canvas), 40, dtype=torch.uint8)
    # draw_bounding_boxes draws XYXY boxes; for rotated boxes give it the four
    # corners (XYXYXYXY) and it draws the polygon.
    corners = F.convert_bounding_box_format(rotated, new_format="XYXYXYXY")
    drawn = utils.draw_bounding_boxes(image, axis, colors="#E69F00", width=2)
    drawn = utils.draw_bounding_boxes(drawn, corners, colors="#56B4E9", width=2)
    return {
        "rows": rows,
        "all formats": [f.name for f in tv_tensors.BoundingBoxFormat],
        "rotated to XYXY": error,
        "drawing (orange XYXY, blue rotated)": drawn,
    }


def _sample(size: int = 128) -> dict[str, Any]:
    sc = scene(size)
    canvas = (size, size)
    return {
        "image": sc["image"],
        "boxes": tv_tensors.BoundingBoxes(sc["boxes"], format="XYXY", canvas_size=canvas),
        "masks": sc["masks"],
        "labels": sc["labels"],
        "keypoints": tv_tensors.KeyPoints(sc["keypoints"], canvas_size=canvas),
    }


@demo("A detection pipeline keeps boxes, masks and keypoints in sync")
def detection_pipeline(crop: str = "RandomIoUCrop", seed: int = 0) -> dict[str, Any]:
    """The SSD-style recipe applied to a whole sample dictionary.

    Transforms accept any nesting of dicts, lists and tuples and find the
    TVTensors inside. RandomIoUCrop picks a crop that overlaps the boxes by at
    least a sampled IoU, and zeroes every box whose centre falls outside the crop
    (even if part of the object is still visible); SanitizeBoundingBoxes then
    removes those degenerate boxes and, with them, their labels and masks.
    """
    sample = _sample()
    crops = {
        "RandomIoUCrop": [v2.RandomIoUCrop()],
        "RandomZoomOut": [
            v2.RandomZoomOut(
                fill={tv_tensors.Image: (128, 128, 128), "others": 0}, side_range=(1.0, 2.5), p=1.0
            )
        ],
        "RandomZoomOut + RandomIoUCrop": [
            v2.RandomZoomOut(fill=0, side_range=(1.0, 2.5), p=1.0),
            v2.RandomIoUCrop(),
        ],
    }
    pipeline = v2.Compose(
        [
            v2.RandomPhotometricDistort(p=1.0),
            *crops[crop],
            v2.RandomHorizontalFlip(p=0.5),
            v2.Resize((128, 128)),
            # Clamp first, so partly visible objects are cut to the image rather
            # than dropped; then drop what is left too small.
            v2.ClampBoundingBoxes("soft"),
            v2.SanitizeBoundingBoxes(min_size=3),
            v2.ClampKeyPoints(),
        ]
    )
    with seeded(seed):
        out = pipeline({**sample, "masks": tv_tensors.Mask(sample["masks"])})
    # get_bounding_boxes / get_keypoints find the one BoundingBoxes / KeyPoints
    # object in any structure; custom transforms use them in make_params.
    flat = list(out.values())
    return {
        "before": _draw(sample),
        "after": _draw(out),
        "labels before": sample["labels"].tolist(),
        "labels after": out["labels"].tolist(),
        "boxes after": [[round(v, 1) for v in b] for b in v2.get_bounding_boxes(flat).tolist()],
        "masks after": int(out["masks"].shape[0]),
        "keypoints after": v2.get_keypoints(flat).tolist(),
        "image size after": tuple(out["image"].shape[-2:]),
    }


@demo("Clamping and sanitizing boxes and keypoints")
def clamp_and_sanitize(shift: int = 24, clamping_mode: str = "soft") -> dict[str, Any]:
    """Push objects past the right edge, then compare what each clean-up step does.

    A box's `clamping_mode` ("soft" by default, "hard", or None) decides whether
    transforms clamp it automatically. Clamp keeps a partly visible object as a
    smaller box; Sanitize removes boxes that are degenerate or reach outside the
    image (and the matching labels), and keypoints outside the image.
    """
    canvas = (64, 64)
    mode = None if clamping_mode == "None" else clamping_mode
    boxes = tv_tensors.BoundingBoxes(
        [[4, 8, 20, 24], [30, 30, 50, 44], [44, 4, 60, 20]],
        format="XYXY",
        canvas_size=canvas,
        clamping_mode=mode,
    )
    points = tv_tensors.KeyPoints([[10, 10], [40, 36], [52, 12]], canvas_size=canvas)
    labels = torch.tensor([1, 2, 3])
    # The affine kernel for boxes applies the box's clamping_mode itself, so the
    # result already depends on the mode before any explicit clamp step.
    moved = F.affine(boxes, angle=0.0, translate=[shift, 0], scale=1.0, shear=[0.0, 0.0])
    moved_points = F.affine(points, angle=0.0, translate=[shift, 0], scale=1.0, shear=[0.0, 0.0])
    sanitized = v2.SanitizeBoundingBoxes()({"boxes": moved, "labels": labels})
    kept_boxes, valid = F.sanitize_bounding_boxes(moved, min_size=1.0)
    kept_points, valid_points = F.sanitize_keypoints(moved_points)
    return {
        "boxes before": boxes.tolist(),
        f"after shifting right by {shift} (clamping_mode={mode})": moved.tolist(),
        'ClampBoundingBoxes("hard")': v2.ClampBoundingBoxes("hard")(moved).tolist(),
        "F.clamp_bounding_boxes (box's own mode)": F.clamp_bounding_boxes(moved).tolist(),
        "SanitizeBoundingBoxes: boxes": sanitized["boxes"].tolist(),
        "SanitizeBoundingBoxes: labels": sanitized["labels"].tolist(),
        "F.sanitize_bounding_boxes valid mask": valid.tolist(),
        "keypoints after shift": moved_points.tolist(),
        "ClampKeyPoints / F.clamp_keypoints": F.clamp_keypoints(moved_points).tolist(),
        "SanitizeKeyPoints": v2.SanitizeKeyPoints()(moved_points).tolist(),
        "F.sanitize_keypoints valid mask": valid_points.tolist(),
        "boxes kept by F.sanitize_bounding_boxes": len(kept_boxes),
        "keypoints kept": len(kept_points),
    }


@demo("Rotation: axis-aligned boxes grow, rotated boxes stay tight")
def rotated_boxes(angle: float = 35.0) -> dict[str, Any]:
    """Rotate the scene with XYXY boxes and with rotated CXCYWHR boxes (beta).

    An axis-aligned box cannot represent a tilted object, so after a rotation it
    becomes the box around the rotated corners, and gains background area. A
    rotated box keeps its width and height and just turns.
    """
    sample = _sample(128)
    axis = sample["boxes"]
    xyxy = axis.as_subclass(torch.Tensor)
    as_rotated = torch.cat(
        [(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2], torch.zeros(len(xyxy), 1)],
        dim=1,
    )
    rotated = tv_tensors.BoundingBoxes(as_rotated, format="CXCYWHR", canvas_size=(128, 128))
    rot = v2.RandomRotation((angle, angle))
    img, axis_out, rotated_out = rot(sample["image"], axis, rotated)
    corners = F.convert_bounding_box_format(rotated_out, new_format="XYXYXYXY")
    drawn_axis = utils.draw_bounding_boxes(img, axis_out, colors="#E69F00", width=2)
    drawn_rot = utils.draw_bounding_boxes(img, corners, colors="white", width=2)
    area_axis = ((axis_out[:, 2] - axis_out[:, 0]) * (axis_out[:, 3] - axis_out[:, 1])).sum()
    area_rot = (rotated_out[:, 2] * rotated_out[:, 3]).sum()
    return {
        "axis-aligned (XYXY)": drawn_axis,
        "rotated (CXCYWHR)": drawn_rot,
        "total box area before": float((as_rotated[:, 2] * as_rotated[:, 3]).sum()),
        "total area, axis-aligned after": float(area_axis),
        "total area, rotated after": float(area_rot),
        "rotated angles after": rotated_out[:, 4].tolist(),
    }


@demo("Video: temporal subsampling and per-clip randomness")
def video_subsample(num_samples: int = 6, frames: int = 24) -> dict[str, Any]:
    """`UniformTemporalSubsample` picks evenly spaced frames from a `Video`.

    Video models take a fixed number of frames, while clips have any length.
    Spatial transforms on a Video draw their parameters once per clip, so every
    frame gets the same crop; drawing per frame would make the clip jitter.
    """
    video = tv_tensors.Video(moving_square_video(frames=frames, size=64))
    picked = v2.UniformTemporalSubsample(num_samples)(video)
    # Recover which frames were picked from the square's position, which moves
    # monotonically with time.
    first_column = (picked[:, 0, 32] == 255).float().argmax(dim=-1)
    all_columns = (video[:, 0, 32] == 255).float().argmax(dim=-1)
    indices = [int((all_columns == c).nonzero()[0]) for c in first_column.tolist()]
    with seeded(0):
        cropped = v2.RandomResizedCrop(48, scale=(0.3, 0.6))(picked)
    functional = F.uniform_temporal_subsample(video, num_samples)
    return {
        "input shape (T, C, H, W)": tuple(video.shape),
        "output shape": tuple(picked.shape),
        "frame indices picked": indices,
        "frames": picked,
        "frames after one RandomResizedCrop": cropped,
        "output type": type(cropped).__name__,
        "functional gives the same frames": bool(torch.equal(functional, picked)),
    }
