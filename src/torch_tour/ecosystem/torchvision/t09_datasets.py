"""torchvision/09 · Datasets.

`torchvision.datasets` wraps about seventy public datasets behind one interface
(a `torch.utils.data.Dataset` whose items are `(image, target)` pairs) plus
generic classes for your own folders of images. This topic uses only data it
creates: FakeData, an image folder written to a temporary directory, a custom
`VisionDataset`, and a miniature Pascal VOC tree that shows what
`wrap_dataset_for_transforms_v2` changes. MNIST and CIFAR-10 download only when
you switch downloads on; every other dataset is listed with its constructor.

Docs: https://docs.pytorch.org/vision/stable/datasets.html
      https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_e2e.html
"""

from __future__ import annotations

import inspect
import tempfile
from pathlib import Path
from typing import Any

import torch

from torch_tour.ecosystem.torchvision.t01_transforms import scene, seeded
from torch_tour.env import Unavailable, optional_import
from torch_tour.registry import Api, Topic, demo

datasets = optional_import("torchvision.datasets")
tv_tensors = optional_import("torchvision.tv_tensors")
v2 = optional_import("torchvision.transforms.v2")
utils = optional_import("torchvision.utils")
PIL_Image = optional_import("PIL.Image")

_D = "torchvision.datasets"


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


TOPIC = Topic(
    id="torchvision/09",
    title="Datasets",
    summary=(
        "FakeData through a DataLoader, ImageFolder and DatasetFolder on a folder written to "
        "a temporary directory, a VisionDataset subclass, wrap_dataset_for_transforms_v2 on "
        "a miniature Pascal VOC tree, the constructor of every built-in dataset, and MNIST "
        "or CIFAR-10 behind a download switch."
    ),
    requires=("lib:torchvision",),
    apis=(
        *(Api(f"{_D}.{name}") for name in _all_names()),
        Api(f"{_D}.wrap_dataset_for_transforms_v2"),
        Api(f"{_D}.DatasetFolder.find_classes"),
        Api(f"{_D}.VisionDataset.extra_repr"),
        Api("torchvision.utils.make_grid"),
        Api("torchvision.utils.draw_bounding_boxes"),
    ),
    docs=(
        "https://docs.pytorch.org/vision/stable/datasets.html",
        "https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_e2e.html",
    ),
)


@demo("FakeData through a DataLoader")
def fake_data(n: int = 16, image_size: int = 32, num_classes: int = 4, seed: int = 0) -> dict:
    """`FakeData` makes random PIL images and labels on the fly, for pipeline tests.

    Items are reproducible: image i is drawn from a generator seeded with
    i + random_offset, so the same index always returns the same picture. The
    v2 transform turns each PIL image into a float tensor the DataLoader can stack.
    """
    # Without a transform the items are PIL images, which default_collate cannot stack.
    to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
    raw = datasets.FakeData(
        size=n, image_size=(3, image_size, image_size), num_classes=num_classes, random_offset=seed
    )
    ready = datasets.FakeData(
        size=n,
        image_size=(3, image_size, image_size),
        num_classes=num_classes,
        transform=to_tensor,
        random_offset=seed,
    )
    loader = torch.utils.data.DataLoader(ready, batch_size=8, shuffle=False)
    images, labels = next(iter(loader))
    first, _ = raw[0]
    return {
        "length": len(ready),
        "item type without transform": f"{type(first).__module__}.{type(first).__name__}",
        "batch shape": tuple(images.shape),
        "labels of the first batch": labels.tolist(),
        "same index, same image": bool(torch.equal(ready[3][0], ready[3][0])),
        "grid": utils.make_grid(images, nrow=8),
        "repr": repr(ready),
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


@demo("ImageFolder and DatasetFolder")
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


@demo("A VisionDataset subclass")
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


@demo("wrap_dataset_for_transforms_v2")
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


@demo("All built-in datasets")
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


@demo("MNIST and CIFAR-10 (downloads data)", slow=True)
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
