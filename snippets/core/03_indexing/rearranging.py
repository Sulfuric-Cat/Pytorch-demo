"""Rearranging values: tile, repeat_interleave, roll, flip, rot90

From torch-tour core/03, Indexing, joining and mutating. Runs on its own; needs torch.

Generated from src/torch_tour/core/t03_indexing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import torch


def _grid(rows: int, cols: int) -> torch.Tensor:
    """A matrix whose values spell their own position: row * 10 + column."""
    # With values like 21 ("row 2, column 1") a result can be read back to the
    # cells it came from without any arrows.
    return torch.arange(rows).reshape(rows, 1) * 10 + torch.arange(cols)


def rearranging(shift: int = 1, turns: int = 1) -> dict[str, torch.Tensor]:
    """Functions that keep the values but move or repeat them. All of them copy."""
    x = _grid(2, 3)
    return {
        "x": x,
        # tile repeats the whole tensor; repeat_interleave repeats each element.
        "tile(x, (2, 2))": torch.tile(x, (2, 2)),
        "repeat_interleave(x, 2, dim=1)": torch.repeat_interleave(x, 2, dim=1),
        # A tensor of repeats gives each slice its own count.
        "repeat_interleave(x, tensor([1, 3]), dim=0)": torch.repeat_interleave(
            x, torch.tensor([1, 3]), dim=0
        ),
        # roll shifts with wrap-around along the given dimension...
        f"roll(x, {shift}, dims=1)": torch.roll(x, shift, dims=1),
        # ...and without dims it rolls the flattened tensor, crossing row ends.
        f"roll(x, {shift})": torch.roll(x, shift),
        "flip(x, (0,))": torch.flip(x, (0,)),
        "flip(x, (0, 1))": torch.flip(x, (0, 1)),
        "fliplr(x)": torch.fliplr(x),
        "flipud(x)": torch.flipud(x),
        # rot90 turns counter-clockwise for positive k, in the plane of two dims.
        f"rot90(x, {turns}, (0, 1))": torch.rot90(x, turns, (0, 1)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(rearranging())
