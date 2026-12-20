"""ImageFolder and DatasetFolder

From torch-tour torchvision/09, Datasets. Runs on its own; needs PIL, torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t09_datasets.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import tempfile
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


def _write_folder(root: Path, per_class: int = 3) -> None:
    # The layout ImageFolder expects: one sub-folder per class, any file names.
    sc = scene(32)
    for label, name in enumerate(sc["names"]):
        folder = root / name
        folder.mkdir(parents=True)
        for i in range(per_class):
            # Each class picture is that object alone on black, slightly shifted.
            img = sc["image"] * sc["masks"][label]
            img = torch.roll(img, shifts=i * 3, dims=-1)
            PIL_Image.fromarray(img.permute(1, 2, 0).numpy()).save(folder / f"{i}.png")
        # A file that is not an image: skipped by extension (or is_valid_file).
        (folder / "notes.txt").write_text(f"{name} pictures\n")


def image_folder(per_class: int = 3) -> dict[str, Any]:
    """Load a folder tree where each sub-folder is a class.

    Class indices come from the sorted folder names (`find_classes`), so they
    are stable across machines. `DatasetFolder` is the general version: you
    choose the loader and which files count, here plain text files.
    """
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_folder(root, per_class)
        # Everything is read inside the with block: the files vanish after it.
        images = datasets.ImageFolder(root, transform=v2.ToImage())
        texts = datasets.DatasetFolder(
            root, loader=lambda p: Path(p).read_text().strip(), extensions=(".txt",)
        )
        only_first = datasets.ImageFolder(root, is_valid_file=lambda p: p.endswith("0.png"))
        stacked = torch.stack([images[i][0] for i in range(len(images))])
        return {
            "classes": images.classes,
            "class_to_idx": images.class_to_idx,
            "find_classes": images.find_classes(str(root)),
            "samples (relative path, index)": [
                (str(Path(p).relative_to(root)), t) for p, t in images.samples
            ],
            "targets": images.targets,
            "DatasetFolder items": [texts[i] for i in range(len(texts))],
            "is_valid_file keeps": len(only_first),
            "grid": utils.make_grid(stacked, nrow=per_class, padding=1),
        }


if __name__ == "__main__":
    from pprint import pprint

    pprint(image_folder())
