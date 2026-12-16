"""torchvision/02 · Augmentation policies, CutMix and MixUp, custom transforms.

Augmentation is the cheapest regulariser for vision models: the network sees a
slightly different picture every epoch. This topic shows how v2 transforms are
combined (fixed order, random subset, random choice, random order), the learned
and random policies (AutoAugment, RandAugment, TrivialAugmentWide, AugMix), the
batch-level CutMix and MixUp that also mix the labels, and how to write your own
transform or teach the built-in ones about your own TVTensor type.

Docs: https://docs.pytorch.org/vision/stable/transforms.html#composition
      https://docs.pytorch.org/vision/stable/transforms.html#auto-augmentation
      https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_cutmix_mixup.html
      https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_custom_transforms.html
      https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_custom_tv_tensors.html
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import torch

from torch_tour.ecosystem.torchvision.t01_transforms import scene, seeded
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

tv_tensors = optional_import("torchvision.tv_tensors")
v2 = optional_import("torchvision.transforms.v2")
F = optional_import("torchvision.transforms.v2.functional")
utils = optional_import("torchvision.utils")

_V2 = "torchvision.transforms.v2"
_AUTO = "https://docs.pytorch.org/vision/stable/transforms.html#auto-augmentation"

TOPIC = Topic(
    id="torchvision/02",
    title="Augmentation policies, CutMix and MixUp, custom transforms",
    summary=(
        "Compose, RandomApply, RandomChoice, RandomOrder and Lambda measured over many "
        "draws; AutoAugment with each policy, RandAugment, TrivialAugmentWide, AugMix and "
        "RandomErasing side by side; CutMix and MixUp on a batch with the mixed labels; a "
        "custom v2.Transform and a custom TVTensor taught to the built-in transforms."
    ),
    requires=("lib:torchvision",),
    apis=(
        Api(f"{_V2}.Compose"),
        Api(f"{_V2}.RandomApply"),
        Api(f"{_V2}.RandomChoice"),
        Api(f"{_V2}.RandomOrder"),
        Api(f"{_V2}.Lambda"),
        Api(f"{_V2}.AutoAugment"),
        Api(f"{_V2}.AutoAugmentPolicy", url=_AUTO),
        Api(f"{_V2}.RandAugment"),
        Api(f"{_V2}.TrivialAugmentWide"),
        Api(f"{_V2}.AugMix"),
        Api(f"{_V2}.RandomErasing"),
        Api(f"{_V2}.CutMix"),
        Api(f"{_V2}.MixUp"),
        Api(f"{_V2}.Transform"),
        Api(f"{_V2}.Transform.make_params"),
        Api(f"{_V2}.Transform.transform"),
        Api(f"{_V2}.query_size"),
        Api(f"{_V2}.query_chw"),
        Api(f"{_V2}.functional.register_kernel"),
        Api(f"{_V2}.functional.affine"),
        Api(f"{_V2}.functional.horizontal_flip"),
        Api("torchvision.tv_tensors.TVTensor"),
        Api("torchvision.tv_tensors.wrap"),
        Api("torchvision.tv_tensors.BoundingBoxes"),
        Api("torchvision.utils.draw_bounding_boxes"),
    ),
    docs=(
        "https://docs.pytorch.org/vision/stable/transforms.html",
        "https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_cutmix_mixup.html",
        "https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_custom_transforms.html",
        "https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_custom_tv_tensors.html",
    ),
)


@demo(
    "Composition: Compose, RandomApply, RandomChoice, RandomOrder, Lambda",
    fast={"trials": 100},
)
def composition(p_apply: float = 0.3, trials: int = 400, seed: int = 0) -> dict[str, Any]:
    """Count what the random containers really do over many calls.

    Each "operation" is a `v2.Lambda` that only records its name, so the log of
    one call says which operations ran and in which order. That turns the
    probabilities in the docs into frequencies you can check.
    """
    log: list[str] = []

    def op(name: str) -> Any:
        # Lambda(fn, *types) applies fn only to inputs of those types. Restricting
        # it to Image keeps the log to one entry per call.
        return v2.Lambda(lambda x: (log.append(name), x)[1], tv_tensors.Image)

    pipelines = {
        f"RandomApply([A], p={p_apply})": v2.RandomApply([op("A")], p=p_apply),
        "RandomChoice([A, B, C], p=[0.6, 0.3, 0.1])": v2.RandomChoice(
            [op("A"), op("B"), op("C")], p=[0.6, 0.3, 0.1]
        ),
        "RandomOrder([A, B, C])": v2.RandomOrder([op("A"), op("B"), op("C")]),
        "Compose([A, B, C])": v2.Compose([op("A"), op("B"), op("C")]),
    }
    tiny = tv_tensors.Image(torch.zeros(3, 1, 1, dtype=torch.uint8))
    counts = {}
    with seeded(seed):
        for name, pipe in pipelines.items():
            outcomes: Counter[str] = Counter()
            for _ in range(trials):
                log.clear()
                pipe(tiny)
                outcomes["".join(log) or "(nothing)"] += 1
            counts[name] = {k: v / trials for k, v in sorted(outcomes.items())}

    # The same containers around real transforms: a typical light pipeline.
    pipeline = v2.Compose(
        [
            v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=p_apply),
            v2.RandomChoice(
                [v2.RandomHorizontalFlip(1.0), v2.RandomRotation(25), v2.GaussianBlur(7, sigma=2.0)]
            ),
            v2.RandomOrder([v2.RandomPosterize(4, p=1.0), v2.RandomResizedCrop(96, (0.5, 1))]),
        ]
    )
    img = scene(96)["image"]
    with seeded(seed):
        samples = {f"sample {i}": pipeline(img) for i in range(8)}
    return {"frequencies": counts, "samples": samples}


def _policies(magnitude: int, severity: int) -> dict[str, Any]:
    return {
        "AutoAugment(IMAGENET)": v2.AutoAugment(v2.AutoAugmentPolicy.IMAGENET),
        "AutoAugment(CIFAR10)": v2.AutoAugment(v2.AutoAugmentPolicy.CIFAR10),
        "AutoAugment(SVHN)": v2.AutoAugment(v2.AutoAugmentPolicy.SVHN),
        f"RandAugment(2 ops, magnitude {magnitude})": v2.RandAugment(
            num_ops=2, magnitude=magnitude
        ),
        "TrivialAugmentWide": v2.TrivialAugmentWide(),
        f"AugMix(severity {severity})": v2.AugMix(severity=severity),
        "RandomErasing(p=1)": v2.RandomErasing(p=1.0, value=0.5),
    }


@demo("Automatic augmentation policies")
def auto_augment_gallery(
    magnitude: int = 9, severity: int = 3, samples: int = 5, seed: int = 0, size: int = 96
) -> dict[str, Any]:
    """Several draws from each policy on the same picture.

    AutoAugment replays sub-policies that were searched on ImageNet, CIFAR-10 or
    SVHN; RandAugment picks `num_ops` operations at one shared `magnitude` (out of
    `num_magnitude_bins`=31); TrivialAugmentWide picks one operation at a random
    magnitude and has no knobs; AugMix blends several augmentation chains with the
    original. RandomErasing (the "Augmentation" section) blanks a rectangle.
    """
    img = scene(size)["image"]
    rows = {}
    with seeded(seed):
        for name, transform in _policies(magnitude, severity).items():
            # RandomErasing needs a float image when value is a float in [0, 1].
            if name.startswith("RandomErasing"):
                as_float = F.to_dtype(img, torch.float32, scale=True)
                draws = [
                    F.to_dtype(transform(as_float), torch.uint8, scale=True) for _ in range(samples)
                ]
            else:
                draws = [transform(img) for _ in range(samples)]
            rows[name] = torch.stack(draws)
    return {"rows": rows, "policies": [p.value for p in v2.AutoAugmentPolicy]}


def _batch(size: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Four images, each a flat color with a centred darker square, labels 0..3.
    # No two images share a pixel value, so it is clear (and measurable) which
    # image every pixel of a mixed sample came from. Float,
    # because MixUp blends pixel values and cannot write the result into uint8.
    colors = torch.tensor([[220, 40, 40], [40, 160, 60], [40, 90, 220], [240, 200, 30]]) / 255
    images = colors.view(4, 3, 1, 1).expand(4, 3, size, size).clone()
    q = size // 4
    images[:, :, q : 3 * q, q : 3 * q] *= 0.5
    return images, torch.arange(4)


@demo("CutMix and MixUp on a batch")
def cutmix_mixup(method: str = "CutMix", alpha: float = 1.0, seed: int = 0) -> dict[str, Any]:
    """Mix a batch with its own copy rolled by one, and mix the labels in proportion.

    CutMix pastes a rectangle from the neighbouring sample, MixUp blends the
    whole images; either way the label becomes a weighted pair of one-hot
    vectors. `alpha` shapes the Beta distribution of the mixing weight. They
    operate on a batch, so they go after the DataLoader (or in its collate_fn),
    not in the per-sample pipeline.
    """
    images, labels = _batch(48)
    choices = {
        "CutMix": v2.CutMix(alpha=alpha, num_classes=4),
        "MixUp": v2.MixUp(alpha=alpha, num_classes=4),
        # The usual recipe: pick one of the two per batch.
        "RandomChoice([CutMix, MixUp])": v2.RandomChoice(
            [v2.CutMix(alpha=alpha, num_classes=4), v2.MixUp(alpha=alpha, num_classes=4)]
        ),
    }
    with seeded(seed):
        mixed, soft = choices[method](images, labels)
    # For CutMix the label weight equals the share of pixels kept from the
    # sample itself, which can be measured on the images.
    kept = (mixed == images).all(dim=1).float().mean(dim=(1, 2))
    return {
        "before": images,
        "after": mixed,
        "labels before": labels,
        "labels after": soft,
        "label rows sum to one": bool(torch.allclose(soft.sum(1), torch.ones(4))),
        "share of own pixels kept": kept,
    }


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


@demo("A custom Transform and a custom TVTensor")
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
