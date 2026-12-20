"""A custom Transform and a custom TVTensor

From torch-tour torchvision/02, Augmentation policies, CutMix and MixUp, custom transforms. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t02_augment.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
import torchvision.transforms.v2 as v2
import torchvision.transforms.v2.functional as F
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


_HEATMAP: list[type] = []


def _heatmap_type() -> type:
    """A custom TVTensor, created once and registered with one kernel.

    Kernels are registered in a global table and registering the same pair
    twice raises, so the class is built once per process and kept in `_HEATMAP`.
    """
    if _HEATMAP:
        return _HEATMAP[0]

    class Heatmap(tv_tensors.TVTensor):
        """A per-pixel score map that must follow geometry but not color changes."""

    @F.register_kernel(functional=F.horizontal_flip, tv_tensor_cls=Heatmap)
    def _flip_heatmap(heatmap: Any, **kwargs: Any) -> Any:
        # wrap() turns the plain result back into a Heatmap with the same metadata.
        return tv_tensors.wrap(heatmap.as_subclass(torch.Tensor).flip(-1), like=heatmap)

    _HEATMAP.append(Heatmap)
    return Heatmap


def _translate_class() -> type:
    class RandomTranslate(v2.Transform):
        """Shift everything by the same random offset, up to `fraction` of the size.

        `make_params` runs once per call and sees every input, so the offset is
        drawn once; `transform` runs per input and defers to `F.affine`, which
        already knows how to move images, masks, boxes and keypoints.
        """

        def __init__(self, fraction: float) -> None:
            super().__init__()
            self.fraction = fraction

        def make_params(self, flat_inputs: list[Any]) -> dict[str, Any]:
            # query_size finds the (H, W) of the image, video, mask or boxes
            # among the inputs, and raises if they disagree.
            h, w = v2.query_size(flat_inputs)
            limit = torch.tensor([w, h]) * self.fraction
            dx, dy = ((torch.rand(2) * 2 - 1) * limit).round().int().tolist()
            return {"translate": [dx, dy]}

        def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
            return F.affine(
                inpt, angle=0.0, translate=params["translate"], scale=1.0, shear=[0.0, 0.0]
            )

    return RandomTranslate


def custom_transforms(fraction: float = 0.25, seed: int = 0) -> dict[str, Any]:
    """Subclass `v2.Transform`, and register a kernel for your own TVTensor.

    The custom transform moves image, boxes and mask together because it reuses
    a dispatching functional. The custom `Heatmap` type is ignored (passed
    through unchanged, without an error) by built-in transforms until a kernel
    is registered for it, and then only by the functionals that have one.
    """
    sc = scene(96)
    boxes = tv_tensors.BoundingBoxes(sc["boxes"], format="XYXY", canvas_size=(96, 96))
    translate = _translate_class()(fraction)
    with seeded(seed):
        img, moved_boxes, mask = translate(sc["image"], boxes, sc["masks"])
    # The offset that make_params drew, read back from how far the first box moved
    # (it is not clamped: every box stays inside the canvas for small fractions).
    shift = (moved_boxes[0, :2] - boxes[0, :2]).round().int().tolist()

    heat_cls = _heatmap_type()
    heat = torch.linspace(0, 1, 4).expand(1, 3, 4).clone().as_subclass(heat_cls)

    class Unregistered(tv_tensors.TVTensor):
        pass

    plain = heat.as_subclass(torch.Tensor).clone().as_subclass(Unregistered)
    image = tv_tensors.Image(torch.zeros(3, 3, 4, dtype=torch.uint8))
    _, flipped_heat, flipped_plain = v2.RandomHorizontalFlip(p=1.0)(image, heat, plain)
    _, jittered_heat = v2.ColorJitter(brightness=0.5)(image, heat)
    return {
        "before": utils.draw_bounding_boxes(sc["image"], boxes, colors="white", width=2),
        "after": utils.draw_bounding_boxes(img, moved_boxes, colors="white", width=2),
        "mask after": mask.any(0),
        "offset drawn by make_params (dx, dy)": shift,
        "query_chw of the image": v2.query_chw([sc["image"]]),
        "heatmap row before": heat[0, 0].tolist(),
        "heatmap row after flip (kernel registered)": flipped_heat[0, 0].tolist(),
        "unregistered type after flip (passed through)": flipped_plain[0, 0].tolist(),
        "heatmap after ColorJitter (no color kernel)": jittered_heat[0, 0].tolist(),
        "flip keeps the Heatmap type": type(flipped_heat).__name__,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(custom_transforms())
