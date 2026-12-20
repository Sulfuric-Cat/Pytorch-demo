"""Nesting: switching autocast off for a region

From torch-tour core/30, Automatic mixed precision. Runs on its own; needs torch.

Generated from src/torch_tour/core/t30_amp.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def nesting() -> dict[str, Any]:
    """A region with `enabled=False` inside an autocast region runs in the dtypes it is given.

    Inside such a region the ops no longer cast, so low-precision tensors from
    the surrounding region must be cast back by hand before they meet float32
    ones. Re-entering autocast needs no manual casts.
    """
    g = torch.Generator().manual_seed(0)
    a, b, c, d = (torch.randn(8, 8, generator=g) for _ in range(4))
    out: dict[str, Any] = {}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        e = torch.mm(a, b)
        out["e = mm(a, b) in the region"] = _name(e.dtype)
        with torch.autocast("cpu", enabled=False):
            try:
                torch.mm(c, e)
                out["mm(c, e) with autocast off"] = "worked"
            except RuntimeError as err:
                out["mm(c, e) with autocast off"] = "error: " + str(err).splitlines()[0]
            f = torch.mm(c, e.float())
            out["mm(c, e.float()) with autocast off"] = _name(f.dtype)
        g16 = torch.mm(d, f)
        out["mm(d, f) back in the region"] = _name(g16.dtype)

    # As a decorator, for example on a model's forward method.
    @torch.autocast("cpu", dtype=torch.bfloat16)
    def forward(x: torch.Tensor) -> torch.Tensor:
        return x @ b

    out["@torch.autocast decorated function returns"] = _name(forward(a).dtype)
    out["after it returned, autocast is"] = "on" if torch.is_autocast_enabled("cpu") else "off"
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(nesting())
