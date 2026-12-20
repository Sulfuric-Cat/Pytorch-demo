"""RAFT on two shifted frames

From torch-tour torchvision/06, Video and optical-flow models. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t06_video_flow.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
import torchvision.models.optical_flow as optical_flow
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


def _frame_pair(dx: int, dy: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Frame 2 is frame 1 moved by (dx, dy): a pixel at (x, y) in frame 1 is at
    # (x + dx, y + dy) in frame 2, so the true flow is (dx, dy) everywhere
    # except where the shift uncovered new pixels at the border.
    first = scene(size)["image"]
    second = F.affine(first, angle=0.0, translate=[dx, dy], scale=1.0, shear=[0.0, 0.0])
    return first, second


def _endpoint_errors(flows: list[torch.Tensor], dx: int, dy: int, margin: int) -> list[float]:
    # End-point error: mean distance between predicted and true flow vectors,
    # away from the border band where the truth is unknown.
    truth = torch.tensor([dx, dy], dtype=torch.float32).view(1, 2, 1, 1)
    inner = (slice(None), slice(None), slice(margin, -margin), slice(margin, -margin))
    return [float((f - truth)[inner].norm(dim=1).mean()) for f in flows]


def raft_flow(dx: int = 6, dy: int = -3, num_flow_updates: int = 6, size: int = 128) -> dict:
    """Run RAFT small with random weights on a frame pair with a known motion.

    RAFT returns one flow field per refinement step (`num_flow_updates`); the
    last is the answer. With random weights the fields are noise, which makes
    the colour coding of `flow_to_image` easy to compare with the ground truth
    (hue = direction, saturation = speed). Height and width must be multiples
    of 8 and at least 128, or the correlation pyramid has nothing to pool.
    """
    first, second = _frame_pair(dx, dy, size)
    weights = optical_flow.Raft_Small_Weights.DEFAULT
    # The preset converts both frames to float in [-1, 1].
    a, b = weights.transforms()(first.unsqueeze(0), second.unsqueeze(0))
    with seeded(0):
        net = optical_flow.raft_small(weights=None).eval()
    with torch.inference_mode():
        flows = net(a, b, num_flow_updates=num_flow_updates)
    truth = torch.tensor([dx, dy], dtype=torch.float32).view(2, 1, 1).expand(2, size, size)
    return {
        "frame 1": first,
        "frame 2": second,
        "true flow": utils.flow_to_image(truth),
        "predicted flow (random weights)": utils.flow_to_image(flows[-1][0]),
        "number of returned flows": len(flows),
        "flow shape": tuple(flows[-1].shape),
        "end-point error per update": _endpoint_errors(flows, dx, dy, margin=16),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(raft_flow())
