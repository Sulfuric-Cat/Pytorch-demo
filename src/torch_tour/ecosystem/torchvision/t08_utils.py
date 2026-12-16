"""torchvision/08 · Drawing and grid utilities.

Looking at data is the cheapest debugging there is. `torchvision.utils` draws
boxes, masks, keypoints and optical flow onto image tensors and tiles batches
into one grid, all as tensor operations that return tensors, so the same code
works in a notebook, in TensorBoard (`add_image`) and in a saved PNG.

Docs: https://docs.pytorch.org/vision/stable/utils.html
      https://docs.pytorch.org/vision/stable/auto_examples/others/plot_visualization_utils.html
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

import torch

from torch_tour.ecosystem.torchvision.t01_transforms import SHAPES, scene, seeded
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

utils = optional_import("torchvision.utils")
v2 = optional_import("torchvision.transforms.v2")
PIL_Image = optional_import("PIL.Image")

_U = "torchvision.utils"

TOPIC = Topic(
    id="torchvision/08",
    title="Drawing and grid utilities",
    summary=(
        "make_grid with its padding and normalisation options, draw_bounding_boxes with "
        "labels, fills and fonts, draw_segmentation_masks, draw_keypoints with a skeleton "
        "and visibility, flow_to_image on synthetic motion fields, and save_image to a "
        "temporary PNG read back to check what was written."
    ),
    requires=("lib:torchvision",),
    apis=(
        Api(f"{_U}.make_grid"),
        Api(f"{_U}.draw_bounding_boxes"),
        Api(f"{_U}.draw_segmentation_masks"),
        Api(f"{_U}.draw_keypoints"),
        Api(f"{_U}.flow_to_image"),
        Api(f"{_U}.save_image"),
    ),
    docs=(
        "https://docs.pytorch.org/vision/stable/utils.html",
        "https://docs.pytorch.org/vision/stable/auto_examples/others/plot_visualization_utils.html",
    ),
)


def _batch(n: int, seed: int) -> torch.Tensor:
    """Float images whose value ranges differ: what normalize and scale_each fix."""
    base = scene(64)["image"].float() / 255
    with seeded(seed):
        batch = torch.stack([v2.RandomRotation(180)(base) for _ in range(n)])
    # Image i spans [0, (i + 1) / n], so later images are brighter.
    scale = torch.arange(1, n + 1).float().view(n, 1, 1, 1) / n
    return batch * scale


@demo("Tiling a batch with make_grid")
def grid(
    nrow: int = 4,
    padding: int = 2,
    normalize: bool = False,
    scale_each: bool = False,
    pad_value: float = 1.0,
    n: int = 8,
) -> dict[str, Any]:
    """`make_grid` puts a (B, C, H, W) batch into one (C, H', W') image.

    `nrow` is the number of images per row. `normalize=True` min-max scales
    the values into [0, 1] (over the whole batch, or per image with
    `scale_each=True`), which matters for feature maps or normalised inputs
    that would otherwise be clipped when displayed.
    """
    batch = _batch(n, seed=0)
    tiled = utils.make_grid(
        batch,
        nrow=nrow,
        padding=padding,
        normalize=normalize,
        scale_each=scale_each,
        pad_value=pad_value,
    )
    # A short last row is padded with pad_value, so the height counts full rows.
    rows = math.ceil(n / nrow)
    return {
        "grid": tiled,
        "grid shape": tuple(tiled.shape),
        "expected (rows * (64 + pad) + pad)": (
            rows * (64 + padding) + padding,
            nrow * (64 + padding) + padding,
        ),
        "value range of the batch": (round(float(batch.min()), 3), round(float(batch.max()), 3)),
    }


def font_path() -> str | None:
    """A TrueType font that ships with matplotlib, so `font_size` takes effect.

    Without a `font`, draw_bounding_boxes uses PIL's built-in bitmap font and
    ignores `font_size` with a warning. matplotlib is a dependency of the app
    and bundles DejaVu Sans on every platform.
    """
    try:
        from matplotlib import font_manager

        return font_manager.findfont("DejaVu Sans", fallback_to_default=True)
    except Exception:
        return None


@demo("Boxes with labels")
def draw_boxes(width: int = 2, fill: bool = False, font_size: int = 12, fill_labels: bool = True):
    """`draw_bounding_boxes` on a uint8 (or float) image, one color per box.

    The function returns a new tensor and never modifies its input. Label text
    can have its own colors and a filled background, which keeps it readable on
    busy images; `fill=True` paints the box area half-transparent.
    """
    sc = scene(128)
    colors = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in SHAPES.values()]
    drawn = utils.draw_bounding_boxes(
        sc["image"],
        sc["boxes"],
        labels=sc["names"],
        colors=colors,
        fill=fill,
        width=width,
        font=font_path(),
        font_size=font_size,
        label_colors="white",
        label_background_colors="black",
        fill_labels=fill_labels,
    )
    # Float images in [0, 1] are accepted too, and the result stays float.
    as_float = utils.draw_bounding_boxes(sc["image"].float() / 255, sc["boxes"], colors="white")
    return {
        "drawn": drawn,
        "input unchanged": bool(torch.equal(sc["image"], scene(128)["image"])),
        "dtype for a float input": str(as_float.dtype),
        "font": Path(font_path()).name if font_path() else "PIL default (font_size ignored)",
    }


@demo("Segmentation masks")
def draw_masks(alpha: float = 0.6, from_label_map: bool = False) -> dict[str, Any]:
    """`draw_segmentation_masks` blends boolean masks (N, H, W) over an image.

    A semantic label map (H, W) of class indices is turned into one boolean mask
    per class with a comparison against `arange(num_classes)`; that is the usual
    way to draw a segmentation model's argmax.
    """
    sc = scene(128)
    if from_label_map:
        label_map = (sc["masks"].long() * torch.tensor([1, 2, 3]).view(3, 1, 1)).amax(0)
        # Broadcasting (3, 1, 1) against (H, W) gives (3, H, W): one mask per class 1..3.
        masks = label_map == torch.arange(1, 4).view(3, 1, 1)
    else:
        masks = sc["masks"]
    drawn = utils.draw_segmentation_masks(
        sc["image"], masks, alpha=alpha, colors=["#56B4E9", "#009E73", "#F0E442"]
    )
    return {"drawn": drawn, "mask shape": tuple(masks.shape), "mask dtype": str(masks.dtype)}


# A stick figure: head, neck, hands, hips, feet (x, y in a 128-pixel image).
_FIGURE = [[64, 20], [64, 38], [40, 60], [88, 60], [64, 74], [48, 110], [80, 110]]
_BONES = [(0, 1), (1, 2), (1, 3), (1, 4), (4, 5), (4, 6)]


@demo("Keypoints and a skeleton")
def draw_skeleton(radius: int = 4, width: int = 3, hide_right_hand: bool = False) -> dict:
    """`draw_keypoints` draws points (instances, K, 2) and optional connections.

    `connectivity` lists pairs of keypoint indices to join. `visibility`
    (instances, K) hides points a dataset marks as not visible, together with
    every connection that touches them, instead of drawing them at (0, 0).
    `colors` applies to the points only: the connections are drawn with PIL's
    default line color (white in torchvision 0.29), hence the dark background.
    """
    image = torch.full((3, 128, 128), 40, dtype=torch.uint8)
    points = torch.tensor([_FIGURE], dtype=torch.float32)
    visibility = torch.ones(1, len(_FIGURE), dtype=torch.bool)
    if hide_right_hand:
        visibility[0, 3] = False
    drawn = utils.draw_keypoints(
        image,
        points,
        connectivity=_BONES,
        colors="#E69F00",
        radius=radius,
        width=width,
        visibility=visibility,
    )
    return {"drawn": drawn, "keypoints": len(_FIGURE), "connections": _BONES}


def _flows(size: int) -> dict[str, torch.Tensor]:
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
    return {
        "constant right": torch.stack([torch.ones_like(xs), torch.zeros_like(ys)]),
        "constant down-left": torch.stack([-torch.ones_like(xs), torch.ones_like(ys)]),
        "rotation": torch.stack([-ys, xs]),
        "zoom (expansion)": torch.stack([xs, ys]),
        "shear": torch.stack([ys, torch.zeros_like(xs)]),
    }


@demo("Optical flow as colors")
def flow_colors(size: int = 64, scale: float = 1.0) -> dict[str, Any]:
    """`flow_to_image` maps a (2, H, W) flow to an RGB image: hue is direction, saturation speed.

    The flow is divided by its own largest magnitude first, so the colors show
    relative speed only: a field and the same field times 10 look identical.
    """
    flows = {k: v * scale for k, v in _flows(size).items()}
    images = {k: utils.flow_to_image(v) for k, v in flows.items()}
    # A batch (N, 2, H, W) is accepted too; small fields keep the checks quick.
    small = {k: v[:, ::4, ::4] for k, v in flows.items()}
    batch = utils.flow_to_image(torch.stack(list(small.values())))
    rotation = small["rotation"]
    return {
        "images": images,
        "batched output shape": tuple(batch.shape),
        "scale invariant": bool(
            torch.equal(utils.flow_to_image(rotation), utils.flow_to_image(10 * rotation))
        ),
    }


@demo("Saving a grid with save_image")
def save_roundtrip(nrow: int = 4, fmt: str = "png") -> dict[str, Any]:
    """`save_image` = make_grid + scale to 0..255 + round + write with PIL.

    Reading the file back shows exactly what was stored: PNG is lossless, so it
    equals the rounded grid; JPEG is not. The file lives in a temporary folder
    that is deleted at the end.
    """
    batch = _batch(8, seed=0)
    expected = utils.make_grid(batch, nrow=nrow).mul(255).add(0.5).clamp(0, 255).to(torch.uint8)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"grid.{fmt}"
        utils.save_image(batch, path, nrow=nrow)
        size_kb = path.stat().st_size / 1024
        # Read with PIL, not torchvision.io (deprecated in 0.29 in favour of torchcodec).
        with PIL_Image.open(path) as pil:
            read_back = v2.functional.pil_to_tensor(pil.convert("RGB"))
    return {
        "read back": read_back,
        "file size (KB)": round(size_kb, 1),
        "shape": tuple(read_back.shape),
        "identical to the rounded grid": bool(torch.equal(read_back, expected)),
        "max abs difference": int((read_back.int() - expected.int()).abs().max()),
    }
