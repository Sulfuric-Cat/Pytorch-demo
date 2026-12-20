"""All built-in datasets

From torch-tour torchvision/09, Datasets. Runs on its own; needs torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t09_datasets.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import inspect
from typing import Any

import torchvision.datasets as datasets


def catalogue_groups() -> dict[str, tuple[str, ...]]:
    """Every documented built-in dataset, grouped as in the docs."""
    return {
        "Image classification": (
            "Caltech101", "Caltech256", "CelebA", "CIFAR10", "CIFAR100", "Country211", "DTD",
            "EMNIST", "EuroSAT", "FakeData", "FashionMNIST", "FER2013", "FGVCAircraft",
            "Flickr8k", "Flickr30k", "Flowers102", "Food101", "GTSRB", "INaturalist",
            "ImageNet", "Imagenette", "KMNIST", "LFWPeople", "LSUN", "MNIST", "Omniglot",
            "OxfordIIITPet", "Places365", "PCAM", "QMNIST", "RenderedSST2", "SEMEION", "SBU",
            "StanfordCars", "STL10", "SUN397", "SVHN", "USPS",
        ),
        "Image detection or segmentation": (
            "CocoDetection", "CelebA", "Cityscapes", "Kitti", "OxfordIIITPet", "SBDataset",
            "VOCSegmentation", "VOCDetection", "WIDERFace",
        ),
        "Optical flow": ("FlyingChairs", "FlyingThings3D", "HD1K", "KittiFlow", "Sintel"),
        "Stereo matching": (
            "CarlaStereo", "Kitti2012Stereo", "Kitti2015Stereo", "CREStereo",
            "FallingThingsStereo", "SceneFlowStereo", "SintelStereo", "InStereo2k",
            "ETH3DStereo", "Middlebury2014Stereo",
        ),
        "Image pairs": ("LFWPairs", "PhotoTour"),
        "Image captioning": ("CocoCaptions",),
        "Video classification": ("HMDB51", "Kinetics", "UCF101"),
        "Video prediction": ("MovingMNIST",),
        "Base classes for custom datasets": ("DatasetFolder", "ImageFolder", "VisionDataset"),
    }  # fmt: skip


def _all_names() -> list[str]:
    return sorted({n for names in catalogue_groups().values() for n in names})


def catalogue() -> list[dict[str, Any]]:
    """Each dataset class with its task and constructor, read with `inspect`.

    Nothing is downloaded or opened: the table only reads the signatures. Most
    constructors take `root`, a `split` or `train` flag, `download` and the
    transform arguments; the stereo and flow datasets take `transforms` only.
    """
    rows = []
    for group, names in catalogue_groups().items():
        for name in names:
            cls = getattr(datasets, name)
            params = inspect.signature(cls).parameters
            rows.append(
                {
                    "dataset": name,
                    "task": group,
                    "downloadable": "download" in params,
                    "constructor": f"{name}{inspect.signature(cls)}",
                }
            )
    # Classes exported by the package that the docs do not list (yet).
    listed = set(_all_names())
    for name in sorted(set(datasets.__all__) - listed - {"wrap_dataset_for_transforms_v2"}):
        rows.append(
            {
                "dataset": name,
                "task": "exported but not in the docs",
                "downloadable": None,
                "constructor": "",
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(catalogue())
