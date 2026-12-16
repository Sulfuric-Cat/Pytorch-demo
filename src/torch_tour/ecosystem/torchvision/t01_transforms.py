"""torchvision/01 · Transforms v2: geometry and color.

`torchvision.transforms.v2` is how images (and their boxes, masks and keypoints)
are resized, cropped, warped and recoloured before they reach a model. This topic
applies every geometry and color transform to one synthetic picture, shows the
conversions between PIL images, uint8 and float tensors, checks that one random
draw moves an image and its mask together, and that every transform class is a
thin wrapper over a function in `v2.functional`.

Docs: https://docs.pytorch.org/vision/stable/transforms.html
      https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_illustrations.html
      https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_getting_started.html
"""

from __future__ import annotations

import contextlib
import math
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import torch

from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

tv_tensors = optional_import("torchvision.tv_tensors")
v2 = optional_import("torchvision.transforms.v2")
F = optional_import("torchvision.transforms.v2.functional")

_V2 = "torchvision.transforms.v2"

TOPIC = Topic(
    id="torchvision/01",
    title="Transforms v2: geometry and color",
    summary=(
        "Every v2 geometry and color transform on the same synthetic picture, with one "
        "strength control; resizing and its interpolation modes; the conversions between "
        "PIL images, uint8 and float tensors; one random draw applied to an image and its "
        "mask together; and the functional API behind every transform class."
    ),
    requires=("lib:torchvision",),
    apis=(
        # Geometry
        Api(f"{_V2}.Resize"),
        Api(f"{_V2}.RandomResize"),
        Api(f"{_V2}.RandomShortestSize"),
        Api(f"{_V2}.ScaleJitter"),
        Api(f"{_V2}.RandomResizedCrop"),
        Api(f"{_V2}.RandomCrop"),
        Api(f"{_V2}.CenterCrop"),
        Api(f"{_V2}.FiveCrop"),
        Api(f"{_V2}.TenCrop"),
        Api(f"{_V2}.Pad"),
        Api(f"{_V2}.RandomRotation"),
        Api(f"{_V2}.RandomAffine"),
        Api(f"{_V2}.RandomPerspective"),
        Api(f"{_V2}.ElasticTransform"),
        Api(f"{_V2}.RandomHorizontalFlip"),
        Api(f"{_V2}.RandomVerticalFlip"),
        Api(f"{_V2}.InterpolationMode"),
        # Color and photometric
        Api(f"{_V2}.ColorJitter"),
        Api(f"{_V2}.RandomPhotometricDistort"),
        Api(f"{_V2}.Grayscale"),
        Api(f"{_V2}.RandomGrayscale"),
        Api(f"{_V2}.RGB"),
        Api(f"{_V2}.RandomChannelPermutation"),
        Api(f"{_V2}.GaussianBlur"),
        Api(f"{_V2}.GaussianNoise"),
        Api(f"{_V2}.RandomInvert"),
        Api(f"{_V2}.RandomPosterize"),
        Api(f"{_V2}.RandomSolarize"),
        Api(f"{_V2}.RandomAdjustSharpness"),
        Api(f"{_V2}.RandomAutocontrast"),
        Api(f"{_V2}.RandomEqualize"),
        Api(f"{_V2}.JPEG"),
        Api(f"{_V2}.Normalize"),
        Api(f"{_V2}.LinearTransformation"),
        # Conversion
        Api(f"{_V2}.ToImage"),
        Api(f"{_V2}.ToDtype"),
        Api(f"{_V2}.ToPureTensor"),
        Api(f"{_V2}.PILToTensor"),
        Api(f"{_V2}.ToPILImage"),
        Api(f"{_V2}.Compose"),
        # Functional
        Api(f"{_V2}.functional.resize"),
        Api(f"{_V2}.functional.resized_crop"),
        Api(f"{_V2}.functional.crop"),
        Api(f"{_V2}.functional.center_crop"),
        Api(f"{_V2}.functional.five_crop"),
        Api(f"{_V2}.functional.ten_crop"),
        Api(f"{_V2}.functional.pad"),
        Api(f"{_V2}.functional.rotate"),
        Api(f"{_V2}.functional.affine"),
        Api(f"{_V2}.functional.perspective"),
        Api(f"{_V2}.functional.elastic"),
        Api(f"{_V2}.functional.horizontal_flip"),
        Api(f"{_V2}.functional.vertical_flip"),
        Api(f"{_V2}.functional.adjust_brightness"),
        Api(f"{_V2}.functional.adjust_contrast"),
        Api(f"{_V2}.functional.adjust_saturation"),
        Api(f"{_V2}.functional.adjust_hue"),
        Api(f"{_V2}.functional.adjust_gamma"),
        Api(f"{_V2}.functional.adjust_sharpness"),
        Api(f"{_V2}.functional.autocontrast"),
        Api(f"{_V2}.functional.equalize"),
        Api(f"{_V2}.functional.invert"),
        Api(f"{_V2}.functional.posterize"),
        Api(f"{_V2}.functional.solarize"),
        Api(f"{_V2}.functional.rgb_to_grayscale"),
        Api(f"{_V2}.functional.to_grayscale"),
        Api(f"{_V2}.functional.grayscale_to_rgb"),
        Api(f"{_V2}.functional.permute_channels"),
        Api(f"{_V2}.functional.gaussian_blur"),
        Api(f"{_V2}.functional.gaussian_noise"),
        Api(f"{_V2}.functional.jpeg"),
        Api(f"{_V2}.functional.normalize"),
        Api(f"{_V2}.functional.erase"),
        Api(f"{_V2}.functional.to_image"),
        Api(f"{_V2}.functional.to_dtype"),
        Api(f"{_V2}.functional.pil_to_tensor"),
        Api(f"{_V2}.functional.to_pil_image"),
        Api("torchvision.tv_tensors.Image"),
        Api("torchvision.tv_tensors.Mask"),
    ),
    docs=(
        "https://docs.pytorch.org/vision/stable/transforms.html",
        "https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_illustrations.html",
        "https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_getting_started.html",
    ),
)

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


def _odd(n: float) -> int:
    k = max(1, int(n))
    return k if k % 2 else k + 1


def _geometry(s: float, size: int) -> dict[str, Callable[[], Any]]:
    """Each geometry transform with its main parameter scaled by strength `s` in [0, 1]."""
    small = max(8, round(size * (1 - 0.75 * s)))
    crop = max(8, round(size * (1 - 0.6 * s)))
    return {
        f"Resize({small})": lambda: v2.Resize(small),
        f"RandomResize({small}, {size})": lambda: v2.RandomResize(small, size + 1),
        f"RandomShortestSize([{small}, {size}])": lambda: v2.RandomShortestSize([small, size]),
        f"ScaleJitter(scale {1 - 0.9 * s:.2f}..1)": lambda: v2.ScaleJitter(
            (size, size), scale_range=(1 - 0.9 * s, 1.0)
        ),
        f"RandomResizedCrop(scale {1 - 0.92 * s:.2f}..1)": lambda: v2.RandomResizedCrop(
            size, scale=(1 - 0.92 * s, 1.0)
        ),
        f"RandomCrop({crop}, pad 8)": lambda: v2.RandomCrop(crop, padding=8, fill=128),
        f"CenterCrop({crop})": lambda: v2.CenterCrop(crop),
        f"Pad({round(32 * s)}, reflect)": lambda: v2.Pad(round(32 * s), padding_mode="reflect"),
        f"RandomRotation(±{180 * s:.0f}°)": lambda: v2.RandomRotation(180 * s),
        f"RandomAffine(±{30 * s:.0f}°, shear {25 * s:.0f})": lambda: v2.RandomAffine(
            degrees=30 * s,
            translate=(0.2 * s, 0.2 * s),
            scale=(1 - 0.3 * s, 1 + 0.3 * s),
            shear=25 * s,
        ),
        f"RandomPerspective({0.8 * s:.2f})": lambda: v2.RandomPerspective(0.8 * s, p=1.0),
        f"ElasticTransform(alpha {150 * s:.0f})": lambda: v2.ElasticTransform(alpha=150 * s),
        "RandomHorizontalFlip(p=1)": lambda: v2.RandomHorizontalFlip(p=1.0),
        "RandomVerticalFlip(p=1)": lambda: v2.RandomVerticalFlip(p=1.0),
        f"FiveCrop({crop}) [0 of 5]": lambda: v2.FiveCrop(crop),
        f"TenCrop({crop}) [5 of 10]": lambda: v2.TenCrop(crop),
    }


@demo("Geometry transforms")
def geometry_gallery(strength: float = 0.5, seed: int = 0, size: int = 128) -> dict[str, Any]:
    """Every v2 geometry transform applied to the same picture.

    `strength` scales each transform's main parameter from "no change" (0) to
    "strong" (1), so one slider shows what every knob does. The output sizes are
    reported because the grid draws every result at the same size, which hides
    that Resize and the crops change the pixel count.
    """
    img = scene(size)["image"]
    images, sizes = {"original": img}, {"original": tuple(img.shape[-2:])}
    with seeded(seed):
        for name, build in _geometry(strength, size).items():
            out = build()(img)
            # FiveCrop and TenCrop return a tuple of crops (corners, centre and,
            # for TenCrop, the flipped five). Batch them with torch.stack.
            if isinstance(out, tuple):
                out = out[0] if "FiveCrop" in name else out[5]
            images[name] = out
            sizes[name] = tuple(out.shape[-2:])
    return {"images": images, "sizes": sizes}


def _color(s: float) -> dict[str, Callable[[], Any]]:
    """Each color transform with its main parameter scaled by strength `s` in [0, 1]."""
    to_float = v2.ToDtype(torch.float32, scale=True)
    to_uint8 = v2.ToDtype(torch.uint8, scale=True)
    return {
        f"ColorJitter({s:.2f}, hue {0.5 * s:.2f})": lambda: v2.ColorJitter(
            brightness=s, contrast=s, saturation=s, hue=0.5 * s
        ),
        "RandomPhotometricDistort(p=1)": lambda: v2.RandomPhotometricDistort(
            brightness=(1 - 0.5 * s, 1 + 0.5 * s),
            contrast=(1 - 0.5 * s, 1 + 0.5 * s),
            saturation=(1 - s, 1 + s),
            hue=(-0.25 * s, 0.25 * s),
            p=1.0,
        ),
        f"GaussianBlur(k={_odd(1 + 20 * s)}, σ={0.1 + 4 * s:.1f})": lambda: v2.GaussianBlur(
            _odd(1 + 20 * s), sigma=0.1 + 4 * s
        ),
        f"GaussianNoise(σ={0.3 * s:.2f}) on float": lambda: v2.Compose(
            [to_float, v2.GaussianNoise(sigma=0.3 * s), to_uint8]
        ),
        f"JPEG(quality={max(1, round(100 * (1 - s)))})": lambda: v2.JPEG(
            max(1, round(100 * (1 - s)))
        ),
        f"RandomPosterize(bits={8 - round(7 * s)})": lambda: v2.RandomPosterize(
            8 - round(7 * s), p=1.0
        ),
        f"RandomSolarize(threshold={round(255 * (1 - s))})": lambda: v2.RandomSolarize(
            round(255 * (1 - s)), p=1.0
        ),
        f"RandomAdjustSharpness({1 + 15 * s:.0f})": lambda: v2.RandomAdjustSharpness(
            1 + 15 * s, p=1.0
        ),
        "Grayscale(3)": lambda: v2.Grayscale(num_output_channels=3),
        "RandomGrayscale(p=1)": lambda: v2.RandomGrayscale(p=1.0),
        "RandomChannelPermutation": lambda: v2.RandomChannelPermutation(),
        "RandomInvert(p=1)": lambda: v2.RandomInvert(p=1.0),
        "RandomAutocontrast(p=1)": lambda: v2.RandomAutocontrast(p=1.0),
        "RandomEqualize(p=1)": lambda: v2.RandomEqualize(p=1.0),
        "Grayscale(1) then RGB()": lambda: v2.Compose([v2.Grayscale(1), v2.RGB()]),
    }


@demo("Color and photometric transforms")
def color_gallery(strength: float = 0.5, seed: int = 0, size: int = 128) -> dict[str, Any]:
    """Every v2 color transform applied to the same picture.

    The transforms that only flip a coin (`RandomInvert`, `RandomEqualize`, ...)
    get `p=1` so the effect is always visible. Autocontrast and equalize change
    little on a picture that already spans the full range, which is the point:
    they stretch histograms, they do not invent contrast.
    """
    img = scene(size)["image"]
    images: dict[str, Any] = {"original": img}
    with seeded(seed), warnings.catch_warnings():
        # JPEG encodes and decodes through torchvision.io, whose deprecation
        # warning is about calling torchvision.io directly, not about v2.JPEG.
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="torchvision.io")
        for name, build in _color(strength).items():
            images[name] = build()(img)
    return {
        "images": images,
        "channels": {k: int(v.shape[-3]) for k, v in images.items()},
    }


def _zone_plate(size: int) -> torch.Tensor:
    # Concentric rings whose frequency grows with the radius: every frequency
    # at once, so aliasing appears as false rings (moire) after a bad resize.
    ys, xs = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    r2 = (ys - size / 2) ** 2 + (xs - size / 2) ** 2
    plate = 0.5 + 0.5 * torch.cos(math.pi * r2 / size)
    return (255 * plate).round().to(torch.uint8).expand(3, -1, -1)


@demo("Interpolation modes and antialiasing")
def interpolation_modes(scale: float = 0.25, antialias: bool = True) -> dict[str, Any]:
    """Downscale a zone plate with every `InterpolationMode` that tensors support.

    Shrinking without a low-pass filter keeps only every n-th pixel and turns
    fine detail into false patterns. `antialias=True` (the default for v2) filters
    first; it applies to bilinear and bicubic, while nearest never smooths.
    """
    big = tv_tensors.Image(_zone_plate(256))
    out_size = max(8, round(256 * scale))
    modes = {
        "NEAREST": v2.InterpolationMode.NEAREST,
        "NEAREST_EXACT": v2.InterpolationMode.NEAREST_EXACT,
        "BILINEAR": v2.InterpolationMode.BILINEAR,
        "BICUBIC": v2.InterpolationMode.BICUBIC,
    }
    images = {"original 256 px": big}
    # Aliasing energy: how far the small image is from an ideal area average
    # (box filter). Lower means fewer false rings.
    reference = F.resize(big.float(), [out_size, out_size], antialias=True)
    error = {}
    for name, mode in modes.items():
        small = F.resize(big, [out_size, out_size], interpolation=mode, antialias=antialias)
        images[f"{name} -> {out_size} px"] = small
        error[name] = float((small.float() - reference).abs().mean())
    return {
        "images": images,
        "mean abs difference from antialiased bilinear": error,
        # BOX, HAMMING and LANCZOS exist in the enum for PIL images only.
        "all modes in the enum": [m.name for m in v2.InterpolationMode],
    }


@demo("Conversions between PIL, uint8 and float")
def conversions(size: int = 32) -> dict[str, Any]:
    """The conversion transforms, and what each one does to type, dtype and range.

    The classic bug is feeding uint8 values 0..255 to a model trained on floats in
    0..1: `ToDtype(torch.float32)` alone only casts, `scale=True` also divides by
    255. `ToTensor` (deprecated) did both; v2 splits it into `ToImage` + `ToDtype`.
    """
    img = scene(size)["image"]
    pil = v2.ToPILImage()(img)
    steps = {
        "PIL image": pil,
        "PILToTensor()": v2.PILToTensor()(pil),
        "ToImage()": v2.ToImage()(pil),
        "ToDtype(float32)": v2.ToDtype(torch.float32)(v2.ToImage()(pil)),
        "ToDtype(float32, scale=True)": v2.ToDtype(torch.float32, scale=True)(v2.ToImage()(pil)),
        "ToPureTensor()": v2.ToPureTensor()(v2.ToImage()(pil)),
    }
    rows = []
    for name, value in steps.items():
        if isinstance(value, torch.Tensor):
            row = {
                "step": name,
                "type": type(value).__name__,
                "dtype": str(value.dtype).replace("torch.", ""),
                "shape": str(tuple(value.shape)),
                "min": float(value.min()),
                "max": float(value.max()),
            }
        else:
            row = {
                "step": name,
                "type": type(value).__name__,
                "dtype": value.mode,
                "shape": f"size={value.size}",
                "min": None,
                "max": None,
            }
        rows.append(row)

    # Normalize after scaling: per-channel mean 0, std 1 for these statistics.
    scaled = steps["ToDtype(float32, scale=True)"]
    mean = scaled.mean(dim=(1, 2)).tolist()
    std = scaled.std(dim=(1, 2)).tolist()
    normalized = v2.Normalize(mean, std)(scaled)
    back = v2.ToPILImage()(v2.ToDtype(torch.uint8, scale=True)(scaled))
    # The functional forms do the same; a ToDtype dict casts per type and leaves
    # masks alone (None), which a single dtype would also convert.
    per_type = v2.ToDtype({tv_tensors.Image: torch.float32, "others": None}, scale=True)
    img_f, mask = per_type(img, tv_tensors.Mask(torch.ones(size, size, dtype=torch.uint8)))
    return {
        "rows": rows,
        "normalized channel means": [round(v, 4) for v in normalized.mean(dim=(1, 2)).tolist()],
        "normalized channel stds": [round(v, 4) for v in normalized.std(dim=(1, 2)).tolist()],
        "uint8 -> float -> uint8 -> PIL round trip is exact": v2.PILToTensor()(back).equal(img),
        "functional to_image/to_dtype equal the classes": bool(
            F.to_dtype(F.to_image(pil), torch.float32, scale=True).equal(scaled)
            and F.pil_to_tensor(F.to_pil_image(img)).equal(img)
        ),
        "ToDtype dict: image dtype, mask dtype": (str(img_f.dtype), str(mask.dtype)),
    }


@demo("Whitening with LinearTransformation")
def whitening(correlation: float = 0.8, n: int = 512, seed: int = 0) -> dict[str, Any]:
    """`LinearTransformation` multiplies flattened images by a matrix, e.g. ZCA whitening.

    Neighbouring pixels of natural images are strongly correlated. Whitening
    removes that correlation so every input direction has unit variance. The
    matrix is D x D for D = C*H*W, so this only makes sense for tiny images.
    """
    g = torch.Generator().manual_seed(seed)
    c, h, w = 1, 4, 4
    d = c * h * w
    # Images whose pixels share a common component: correlation between any
    # two pixels is about `correlation`.
    shared = torch.randn(n, 1, generator=g)
    flat = math.sqrt(correlation) * shared + math.sqrt(1 - correlation) * torch.randn(
        n, d, generator=g
    )
    mean = flat.mean(0)
    cov = torch.cov((flat - mean).T)
    evals, evecs = torch.linalg.eigh(cov)
    zca = evecs @ torch.diag(1.0 / torch.sqrt(evals + 1e-5)) @ evecs.T
    transform = v2.LinearTransformation(zca, mean)
    white = torch.stack([transform(x.view(c, h, w)).flatten() for x in flat])
    return {
        "covariance before": cov,
        "covariance after": torch.cov(white.T),
        "matrix shape (D x D)": tuple(zca.shape),
    }


@demo("One random draw for image and mask")
def joint_image_mask(seed: int = 0, wrap_mask: bool = True, size: int = 128) -> dict[str, Any]:
    """A random pipeline applied to an image and its segmentation mask in one call.

    v2 draws the random parameters once per call and applies them to every input
    it recognises. The mask must be a `tv_tensors.Mask`: then it gets the same
    crop and flip but nearest-neighbour resampling, so labels stay integers. A
    plain tensor next to an `Image` is passed through unchanged, and silently
    falls out of sync.
    """
    sc = scene(size)
    # One integer label map: 0 background, 1..3 for the objects.
    label_map = (sc["masks"].int() * torch.tensor([1, 2, 3]).view(3, 1, 1)).amax(0)
    mask = tv_tensors.Mask(label_map) if wrap_mask else label_map
    pipeline = v2.Compose(
        [
            v2.RandomResizedCrop(size, scale=(0.3, 0.7), antialias=True),
            v2.RandomHorizontalFlip(p=1.0),
            v2.RandomRotation(30),
        ]
    )
    with seeded(seed):
        out_img, out_mask = pipeline(sc["image"], mask)

    # Alignment check: inside the mask of each object the image should still be
    # that object's color.
    agree, total = 0, 0
    for label, color in enumerate(SHAPES.values(), start=1):
        region = out_mask == label
        if region.any():
            pixels = out_img[:, region].float().T
            close = (pixels - torch.tensor(color, dtype=torch.float32)).abs().amax(1) < 40
            agree += int(close.sum())
            total += int(region.sum())
    return {
        "image before": sc["image"],
        "mask before": label_map,
        "image after": out_img,
        "mask after": out_mask.as_subclass(torch.Tensor),
        "mask type": type(out_mask).__name__,
        "mask values after": sorted(torch.unique(out_mask).tolist()),
        "mask pixels whose image color matches": round(agree / max(total, 1), 3),
    }


@demo("Classes and functionals")
def functional_equivalents(angle: float = 30.0, brightness: float = 1.5) -> dict[str, Any]:
    """Each transform class with fixed parameters equals a call in `v2.functional`.

    The classes draw random parameters and then call the functional; use the
    functionals directly when the parameters must be chosen by you, for example
    the same crop for a stereo pair. Every functional dispatches on the input
    type, so `F.horizontal_flip` also flips boxes and keypoints correctly.
    """
    sc = scene(64)
    img = sc["image"]
    imgf = F.to_dtype(img, torch.float32, scale=True)
    a, b = angle, brightness
    pairs: dict[str, tuple[Any, Any]] = {
        "Resize(40) / resize": (v2.Resize(40)(img), F.resize(img, [40])),
        "CenterCrop(32) / center_crop": (v2.CenterCrop(32)(img), F.center_crop(img, [32])),
        "Pad(4) / pad": (v2.Pad(4)(img), F.pad(img, [4])),
        "RandomRotation((a, a)) / rotate": (v2.RandomRotation((a, a))(img), F.rotate(img, a)),
        "RandomAffine / affine": (
            v2.RandomAffine(degrees=(a, a))(img),
            F.affine(img, angle=a, translate=[0, 0], scale=1.0, shear=[0.0, 0.0]),
        ),
        "RandomHorizontalFlip(1) / horizontal_flip": (
            v2.RandomHorizontalFlip(1.0)(img),
            F.horizontal_flip(img),
        ),
        "RandomVerticalFlip(1) / vertical_flip": (
            v2.RandomVerticalFlip(1.0)(img),
            F.vertical_flip(img),
        ),
        "ColorJitter(brightness=(b, b)) / adjust_brightness": (
            v2.ColorJitter(brightness=(b, b))(img),
            F.adjust_brightness(img, b),
        ),
        "ColorJitter(contrast=(b, b)) / adjust_contrast": (
            v2.ColorJitter(contrast=(b, b))(img),
            F.adjust_contrast(img, b),
        ),
        "ColorJitter(saturation=(b, b)) / adjust_saturation": (
            v2.ColorJitter(saturation=(b, b))(img),
            F.adjust_saturation(img, b),
        ),
        "ColorJitter(hue=(0.1, 0.1)) / adjust_hue": (
            v2.ColorJitter(hue=(0.1, 0.1))(img),
            F.adjust_hue(img, 0.1),
        ),
        "RandomAdjustSharpness(b, p=1) / adjust_sharpness": (
            v2.RandomAdjustSharpness(b, p=1.0)(img),
            F.adjust_sharpness(img, b),
        ),
        "Grayscale(1) / rgb_to_grayscale": (v2.Grayscale(1)(img), F.rgb_to_grayscale(img)),
        "Grayscale(3) / to_grayscale(3)": (
            v2.Grayscale(3)(img),
            F.to_grayscale(img, num_output_channels=3),
        ),
        "RGB() / grayscale_to_rgb": (
            v2.RGB()(F.rgb_to_grayscale(img)),
            F.grayscale_to_rgb(F.rgb_to_grayscale(img)),
        ),
        "GaussianBlur(5, σ=(1.5, 1.5)) / gaussian_blur": (
            v2.GaussianBlur(5, sigma=(1.5, 1.5))(img),
            F.gaussian_blur(img, [5, 5], [1.5, 1.5]),
        ),
        "RandomInvert(1) / invert": (v2.RandomInvert(1.0)(img), F.invert(img)),
        "RandomPosterize(3, p=1) / posterize": (
            v2.RandomPosterize(3, p=1.0)(img),
            F.posterize(img, 3),
        ),
        "RandomSolarize(128, p=1) / solarize": (
            v2.RandomSolarize(128, p=1.0)(img),
            F.solarize(img, 128),
        ),
        "RandomAutocontrast(1) / autocontrast": (
            v2.RandomAutocontrast(1.0)(img),
            F.autocontrast(img),
        ),
        "RandomEqualize(1) / equalize": (v2.RandomEqualize(1.0)(img), F.equalize(img)),
        "Normalize / normalize": (
            v2.Normalize([0.5] * 3, [0.25] * 3)(imgf),
            F.normalize(imgf, [0.5] * 3, [0.25] * 3),
        ),
        "FiveCrop(24) / five_crop": (v2.FiveCrop(24)(img)[4], F.five_crop(img, [24])[4]),
        "TenCrop(24) / ten_crop": (v2.TenCrop(24)(img)[9], F.ten_crop(img, [24])[9]),
    }
    rows = [
        {"class / functional": k, "identical": bool(torch.equal(c, f))}
        for k, (c, f) in pairs.items()
    ]

    # Functionals with no single-class twin, or with parameters you would want
    # to choose yourself.
    with seeded(0), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module="torchvision.io")
        extra = {
            "adjust_gamma(0.5)": F.adjust_gamma(img, 0.5),
            "permute_channels([2, 0, 1])": F.permute_channels(img, [2, 0, 1]),
            "crop(top=8, left=8, 32x32)": F.crop(img, 8, 8, 32, 32),
            "resized_crop(...) -> 64": F.resized_crop(img, 8, 8, 32, 32, [64, 64]),
            "perspective": F.perspective(
                img,
                startpoints=[[0, 0], [63, 0], [63, 63], [0, 63]],
                endpoints=[[8, 4], [56, 0], [63, 63], [0, 56]],
            ),
            "elastic (sine displacement)": F.elastic(img, _sine_displacement(64, 0.15)),
            "gaussian_noise(σ=0.1) on float": F.to_dtype(
                F.gaussian_noise(imgf, sigma=0.1), torch.uint8, scale=True
            ),
            "jpeg(quality=5)": F.jpeg(img, 5),
            "erase(16:40, 16:40)": F.erase(img, 16, 16, 24, 24, torch.zeros(3, 1, 1)),
        }

    # Dispatch: the same call does the right thing for each type.
    boxes = tv_tensors.BoundingBoxes(sc["boxes"][:1] / 2, format="XYXY", canvas_size=(64, 64))
    flipped = F.horizontal_flip(boxes)
    return {
        "rows": rows,
        "images": {"input": img} | extra,
        "box before -> after horizontal_flip": (boxes[0].tolist(), flipped[0].tolist()),
    }


def _sine_displacement(size: int, amplitude: float) -> torch.Tensor:
    # F.elastic takes a displacement field (1, H, W, 2) in normalised [-1, 1]
    # coordinates; ElasticTransform draws a smoothed random one instead.
    ys = torch.linspace(-1, 1, size)
    dx = amplitude * torch.sin(3 * math.pi * ys).view(size, 1).expand(size, size)
    return torch.stack([dx, torch.zeros(size, size)], dim=-1).unsqueeze(0)
