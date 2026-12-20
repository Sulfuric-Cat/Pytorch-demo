"""A VisionDataset subclass

From torch-tour torchvision/09, Datasets. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t09_datasets.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchvision.datasets as datasets
import torchvision.transforms.v2 as v2
import torchvision.tv_tensors as tv_tensors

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


def _shapes_dataset_class() -> type:
    class ShapesDataset(datasets.VisionDataset):
        """A VisionDataset over the synthetic scene's three objects.

        VisionDataset stores the transforms and builds the repr; a subclass
        only implements `__getitem__` and `__len__` (and `extra_repr`).
        """

        def __init__(self, size: int = 48, **kwargs: Any) -> None:
            super().__init__(root=None, **kwargs)
            self.sc = scene(size)

        def __len__(self) -> int:
            return len(self.sc["names"])

        def __getitem__(self, index: int) -> tuple[Any, Any]:
            image = self.sc["image"] * self.sc["masks"][index]
            target = {"name": self.sc["names"][index], "box": self.sc["boxes"][index]}
            # `self.transforms` combines transform and target_transform (a
            # StandardTransform), or is the joint `transforms` callable.
            if self.transforms is not None:
                image, target = self.transforms(image, target)
            return image, target

        def extra_repr(self) -> str:
            return f"Objects: {', '.join(self.sc['names'])}"

    return ShapesDataset


def custom_vision_dataset(flip: bool = True) -> dict[str, Any]:
    """Subclass `VisionDataset` to get its transform handling and repr for free.

    `transform` and `target_transform` act on image and target separately.
    `transforms` (plural) receives both at once, which a v2 transform needs to
    keep a box aligned with a flipped image; the two styles are exclusive.
    """
    # The class is built inside a function so this module imports without torchvision.
    cls = _shapes_dataset_class()
    separate = cls(
        transform=v2.RandomHorizontalFlip(p=1.0 if flip else 0.0),
        target_transform=lambda t: t["name"].upper(),
    )
    joint = cls(transforms=v2.RandomHorizontalFlip(p=1.0 if flip else 0.0))
    try:
        cls(transform=v2.ToImage(), transforms=v2.ToImage())
        exclusive = "no error"
    except ValueError as err:
        exclusive = str(err)
    image, name = separate[0]
    return {
        "repr": repr(separate),
        "item with transform/target_transform": (tuple(image.shape), name),
        "transforms type": type(separate.transforms).__name__,
        "joint transforms item target": {k: str(v) for k, v in joint[0][1].items()},
        "passing both styles": exclusive,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(custom_vision_dataset())
