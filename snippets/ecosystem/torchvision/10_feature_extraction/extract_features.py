"""create_feature_extractor on a ResNet-18

From torch-tour torchvision/10, Feature extraction. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t10_feature_extraction.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
import torchvision.models as models
import torchvision.models.feature_extraction as feature_extraction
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


class TrainOnlyNoise(torch.nn.Module):
    """A toy model whose forward branches on `self.training`, like many real ones."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 4, 3)
        self.head = torch.nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        if self.training:
            # Feature noise as augmentation: this node exists only in training.
            h = h + 0.1 * torch.randn_like(h)
        return self.head(h.mean(dim=(2, 3)))


def _model(name: str) -> torch.nn.Module:
    # Random weights: node names and shapes do not depend on training.
    with seeded(0):
        if name == "toy (training-only branch)":
            return TrainOnlyNoise().eval()
        return models.get_model(name, weights=None).eval()


def _resnet_nodes() -> dict[str, str]:
    """Node -> output key. Includes a function result ("layer1.0.add") on purpose."""
    return {
        "x": "input",
        "relu": "stem",
        "layer1.0.add": "first residual sum",
        "layer1": "layer1",
        "layer2": "layer2",
        "layer3": "layer3",
        "layer4": "layer4",
        "flatten": "pooled vector",
    }


def extract_features(nodes: tuple[str, ...] = ("relu", "layer1", "layer2", "layer3", "layer4")):
    """Ask for named nodes and get a dict of their outputs from one forward pass.

    `return_nodes` maps node names to the keys of the output dict. The new
    module is a `torch.fx.GraphModule` that contains only the part of the graph
    those nodes need: nothing after the last requested node is computed.
    """
    net = _model("resnet18")
    names = _resnet_nodes()
    extractor = feature_extraction.create_feature_extractor(
        net, return_nodes={n: names[n] for n in nodes}
    )
    x = (scene(128)["image"].float() / 255).unsqueeze(0)
    with torch.inference_mode():
        features = extractor(x)
    # Averaging over channels gives one picture per map; 512 channels of layer4
    # would not fit on a screen.
    maps = {k: v[0].mean(0) for k, v in features.items() if v.ndim == 4}
    return {
        "shapes": {k: tuple(v.shape) for k, v in features.items()},
        "channel-mean maps": maps,
        "extractor is a torch.fx.GraphModule": isinstance(extractor, torch.fx.GraphModule),
        "submodules kept": sorted(name for name, _ in extractor.named_children()),
        "fc is dropped (not needed)": not hasattr(extractor, "fc"),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(extract_features())
