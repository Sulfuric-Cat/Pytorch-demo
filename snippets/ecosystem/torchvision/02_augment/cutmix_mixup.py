"""CutMix and MixUp on a batch

From torch-tour torchvision/02, Augmentation policies, CutMix and MixUp, custom transforms. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t02_augment.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
import torchvision.transforms.v2 as v2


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(cutmix_mixup())
