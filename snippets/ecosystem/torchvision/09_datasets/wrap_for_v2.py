"""wrap_dataset_for_transforms_v2

From torch-tour torchvision/09, Datasets. Runs on its own; needs PIL, torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t09_datasets.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import PIL.Image as PIL_Image
import torch
import torchvision.datasets as datasets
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


_VOC_XML = """<annotation><filename>{name}.jpg</filename>
<size><width>{w}</width><height>{h}</height><depth>3</depth></size>
{objects}</annotation>"""


_VOC_OBJECT = """<object><name>{label}</name><difficult>0</difficult><bndbox>
<xmin>{x0}</xmin><ymin>{y0}</ymin><xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox></object>
"""


def _write_voc(root: Path, size: int = 96) -> None:
    # The directory layout VOCDetection reads when download=False.
    base = root / "VOCdevkit" / "VOC2012"
    for sub in ("JPEGImages", "Annotations", "ImageSets/Main"):
        (base / sub).mkdir(parents=True)
    sc = scene(size)
    # Pascal VOC class names; the scene's objects play a tvmonitor, a dog and a boat.
    labels = ["tvmonitor", "dog", "boat"]
    objects = "".join(
        _VOC_OBJECT.format(
            label=lab, x0=int(b[0]) + 1, y0=int(b[1]) + 1, x1=int(b[2]), y1=int(b[3])
        )
        for lab, b in zip(labels, sc["boxes"].tolist(), strict=True)
    )
    PIL_Image.fromarray(sc["image"].permute(1, 2, 0).numpy()).save(
        base / "JPEGImages" / "scene.jpg", quality=95
    )
    (base / "Annotations" / "scene.xml").write_text(
        _VOC_XML.format(name="scene", w=size, h=size, objects=objects)
    )
    (base / "ImageSets" / "Main" / "train.txt").write_text("scene\n")


def wrap_for_v2(seed: int = 0) -> dict[str, Any]:
    """Make an old-style dataset return TVTensors that v2 transforms understand.

    VOCDetection returns a PIL image and the parsed XML as nested dicts of
    strings: no v2 transform can move those boxes. The wrapper converts each item
    to an Image plus {"boxes": BoundingBoxes, "labels": tensor}, so a detection
    pipeline can be passed as `transforms`.
    """
    with tempfile.TemporaryDirectory() as tmp:
        _write_voc(Path(tmp))
        raw = datasets.VOCDetection(tmp, year="2012", image_set="train")
        pipeline = v2.Compose(
            [
                v2.ToImage(),
                v2.RandomZoomOut(fill=128, side_range=(1.0, 2.0), p=1.0),
                v2.RandomHorizontalFlip(p=1.0),
                v2.Resize((96, 96)),
            ]
        )
        wrapped = datasets.wrap_dataset_for_transforms_v2(
            datasets.VOCDetection(tmp, year="2012", image_set="train", transforms=pipeline)
        )
        raw_image, raw_target = raw[0]
        # The pipeline's random draws use the global generator (no generator
        # argument); seeded() fixes it for this call and restores it afterwards.
        with seeded(seed):
            image, target = wrapped[0]
        first_object = raw_target["annotation"]["object"][0]
    return {
        "raw item": (
            f"{type(raw_image).__module__}.{type(raw_image).__name__}",
            type(raw_target).__name__,
        ),
        "raw target (first object)": first_object,
        "wrapped item": (f"{type(image).__module__}.{type(image).__name__}", sorted(target)),
        "boxes type": type(target["boxes"]).__name__,
        "boxes": target["boxes"].tolist(),
        "labels (VOC class indices)": target["labels"].tolist(),
        "drawn": utils.draw_bounding_boxes(image, target["boxes"], colors="white", width=2),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(wrap_for_v2())
