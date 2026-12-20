"""NaN-aware reductions

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


def nan_reductions() -> list[dict[str, Any]]:
    """One missing value poisons an ordinary reduction; the nan* variants skip it."""
    x = torch.tensor([1.0, torch.nan, 3.0, 2.0])
    pairs: dict[str, tuple[Any, Any]] = {
        "sum / nansum": (torch.sum(x), torch.nansum(x)),
        "mean / nanmean": (torch.mean(x), torch.nanmean(x)),
        "median / nanmedian": (torch.median(x), torch.nanmedian(x)),
        "quantile / nanquantile (q=0.5)": (torch.quantile(x, 0.5), torch.nanquantile(x, 0.5)),
        # No nanmax exists. fmax ignores a nan when the other operand is a
        # number, so reducing with it against -inf does the job.
        "amax / fmax against -inf, then amax": (
            torch.amax(x),
            torch.fmax(x, torch.tensor(-torch.inf)).amax(),
        ),
    }
    rows = [
        {"reduction": name, "plain": plain.item(), "nan-aware": aware.item()}
        for name, (plain, aware) in pairs.items()
    ]
    # Sorting places nan last, so argmax points at the nan.
    rows.append(
        {
            "reduction": "argmax / argmax of nan_to_num(x, nan=-inf)",
            "plain": torch.argmax(x).item(),
            "nan-aware": torch.argmax(torch.nan_to_num(x, nan=-torch.inf)).item(),
        }
    )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(nan_reductions())
