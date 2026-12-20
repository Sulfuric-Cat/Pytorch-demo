"""BatchNorm under vmap: replace_all_batch_norm_modules_

From torch-tour core/17, torch.func transforms. Runs on its own; needs torch.

Generated from src/torch_tour/core/t17_func.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.func import replace_all_batch_norm_modules_, vmap


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def batch_norm_under_vmap() -> dict[str, Any]:
    """Why BatchNorm breaks vmap, and the one-line patch.

    BatchNorm updates its running mean and variance in place. Under vmap the
    update would have to write a batch of statistics into a buffer that holds
    one. `replace_all_batch_norm_modules_` switches the running statistics off,
    so the layer normalises with the current batch only.
    """
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))
    groups = torch.randn(5, 6, 3)
    refusal = _error(lambda: vmap(net)(groups))

    patched = copy.deepcopy(net)
    # In place (trailing underscore) and returns the same module.
    returned = replace_all_batch_norm_modules_(patched)
    out = vmap(patched)(groups)
    loop = torch.stack([patched(group) for group in groups])
    return {
        "vmap over a model with BatchNorm": refusal,
        "returns the module it patched": returned is patched,
        "running_mean after the patch": patched[1].running_mean,
        "track_running_stats after the patch": patched[1].track_running_stats,
        "vmap output shape": tuple(out.shape),
        "equals a loop over the groups": bool(torch.allclose(out, loop, atol=1e-6)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(batch_norm_under_vmap())
