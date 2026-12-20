"""rearrange: einops notation without einops

From torch-tour core/17, torch.func transforms. Runs on its own; needs torch.

Generated from src/torch_tour/core/t17_func.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.func import rearrange


def rearrange_demo(patch: int = 2) -> list[dict[str, Any]]:
    """`torch.func.rearrange`, a built-in version of `einops.rearrange`.

    One pattern string names every axis and says where it goes, replacing
    chains of permute, reshape and stack whose intent is hard to read back.
    """
    images = torch.arange(2 * 4 * 6 * 3.0).reshape(2, 4, 6, 3)
    rows = []
    for pattern, lengths in (
        ("b h w c -> b c h w", {}),
        ("b h w c -> b (h w c)", {}),
        ("b h w c -> (b h) w c", {}),
        ("b (h p) (w q) c -> b h w (p q c)", {"p": patch, "q": patch}),
    ):
        try:
            # Axes in parentheses are merged (right side) or split (left side);
            # a split needs one of the two lengths given by keyword.
            shape: Any = tuple(rearrange(images, pattern, **lengths).shape)
        except Exception as err:
            # A patch size that does not divide the image is refused.
            shape = f"{type(err).__name__}: {err}"
        rows.append({"pattern": pattern, "lengths": str(lengths or ""), "output shape": shape})
    as_channels_first = rearrange(images, "b h w c -> b c h w")
    rows.append(
        {
            "pattern": "b h w c -> b c h w",
            "lengths": "equals permute(0, 3, 1, 2)",
            "output shape": bool(torch.equal(as_channels_first, images.permute(0, 3, 1, 2))),
        }
    )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(rearrange_demo())
