"""FakeData through a DataLoader

From torch-tour torchvision/09, Datasets. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t09_datasets.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import torch
import torchvision.datasets as datasets
import torchvision.transforms.v2 as v2
import torchvision.utils as utils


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(fake_data())
