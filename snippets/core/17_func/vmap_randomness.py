"""Randomness inside vmap

From torch-tour core/17, torch.func transforms. Runs on its own; needs torch.

Generated from src/torch_tour/core/t17_func.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.func import vmap


def vmap_randomness(mode: str = "error") -> dict[str, Any]:
    """What `randomness="error" | "different" | "same"` does to a random call.

    Under vmap one call to `torch.rand` stands for a whole batch of calls, and
    torch cannot guess whether each sample should get its own draw. So the
    default refuses, and you choose.
    """
    torch.manual_seed(0)

    def noisy(sample: torch.Tensor) -> torch.Tensor:
        return sample + torch.rand(())

    try:
        result: Any = vmap(noisy, randomness=mode)(torch.zeros(5)).tolist()
    except RuntimeError as err:
        result = f"RuntimeError: {err}"
    return {
        "mode": mode,
        "vmap(lambda s: s + torch.rand(()))(zeros(5))": result,
        "distinct values in the batch": len(set(result)) if isinstance(result, list) else None,
        # Dropout is the usual place this matters: "different" gives every
        # sample its own mask, "same" reuses one mask for the whole batch.
        "use": {
            "error": "default: refuse, so the choice is explicit",
            "different": "independent draw per sample (per-sample dropout masks)",
            "same": "one draw shared by the batch (same mask for an ensemble)",
        }[mode],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(vmap_randomness())
