"""MNIST and CIFAR-10 (downloads data)

From torch-tour torchvision/09, Datasets. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t09_datasets.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torchvision.datasets as datasets
import torchvision.transforms.v2 as v2
import torchvision.utils as utils


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def real_dataset(name: str = "MNIST", download: bool = False, n: int = 32) -> dict[str, Any]:
    """Download a classic dataset into data/torchvision/ and show a few training images.

    torchvision verifies each archive's checksum and skips the download when the
    files are already there, so switching this on twice costs nothing extra.
    """
    sizes = {"MNIST": "about 12 MB to download, about 66 MB on disk", "CIFAR10": "about 163 MB"}
    if not download:
        raise Unavailable(
            f"This downloads {name} ({sizes[name]}) into data/torchvision/.",
            "Switch 'download' on to fetch it.",
        )
    # Relative to the working directory, i.e. the project root under `uv run`.
    root = Path("data") / "torchvision"
    cls = datasets.MNIST if name == "MNIST" else datasets.CIFAR10
    data = cls(root, train=True, download=True, transform=v2.ToImage())
    images = torch.stack([data[i][0] for i in range(n)])
    labels = [data.classes[data[i][1]] for i in range(n)]
    return {
        "length": len(data),
        "classes": data.classes,
        "grid": utils.make_grid(images, nrow=8),
        "labels": labels,
        "image shape": tuple(images.shape[1:]),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(real_dataset())
