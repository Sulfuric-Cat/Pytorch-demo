"""Teaching collate a new type: collate_fn_map

From torch-tour core/31, Datasets and DataLoader. Runs on its own; needs torch.

Generated from src/torch_tour/core/t31_data.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import default_collate
from torch.utils.data._utils.collate import collate, default_collate_fn_map


@dataclass
class Point:
    """A custom sample type that default_collate does not know."""

    x: float
    y: float


def collate_points(batch: list[Point], *, collate_fn_map: dict | None = None) -> torch.Tensor:
    """How to batch Points: an (N, 2) tensor. The keyword argument is required by `collate`."""
    return torch.tensor([[p.x, p.y] for p in batch])


def collate_registry() -> dict[str, Any]:
    """`collate` walks the sample structure and looks each leaf type up in a map.

    `default_collate` is `collate` with `default_collate_fn_map`. Copying that
    map and adding an entry teaches it a new type without rewriting the
    recursion through tuples and dicts. Updating `default_collate_fn_map`
    itself also works, but changes every DataLoader in the process.
    """
    batch = [{"point": Point(0.0, 1.0), "label": 0}, {"point": Point(2.0, 3.0), "label": 1}]
    try:
        default_collate(batch)
        default_result = "worked"
    except TypeError as err:
        default_result = "TypeError: " + str(err).splitlines()[0][:90]
    # A copy plus one entry: the process-wide default map stays as it was.
    extended = {**default_collate_fn_map, Point: collate_points}
    result = collate(batch, collate_fn_map=extended)
    return {
        "default_collate": default_result,
        "types in default_collate_fn_map": [
            getattr(t, "__name__", str(t)) for t in default_collate_fn_map
        ],
        "with Point added: point": result["point"].tolist(),
        "with Point added: label": result["label"].tolist(),
        "default map left unchanged": Point not in default_collate_fn_map,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(collate_registry())
