"""share_memory_ and is_shared

From torch-tour core/42, Multiprocessing and futures. Runs on its own; needs torch.

Generated from src/torch_tour/core/t42_multiprocessing.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def shared_memory_tensor(n: int = 6) -> dict[str, Any]:
    """Move a tensor's storage into shared memory, in place."""
    t = torch.arange(float(n))
    before = t.is_shared()
    view = t[:2]
    # In place: the tensor object stays the same, its storage moves to a shared
    # segment. Views created earlier follow, because they use the same storage.
    same_object = t.share_memory_() is t
    model = nn.Linear(4, 2)
    # share_memory() on a module does this for every parameter and buffer. It
    # is what lets several processes update one set of weights.
    model.share_memory()
    return {
        "is_shared() before": before,
        "is_shared() after share_memory_()": t.is_shared(),
        "share_memory_() returns the same tensor": same_object,
        "a view made earlier is shared too": view.is_shared(),
        # A new tensor computed from a shared one lives in ordinary memory again.
        "(t * 2).is_shared()": (t * 2).is_shared(),
        "t.clone().is_shared()": t.clone().is_shared(),
        "parameters shared after model.share_memory()": all(
            p.is_shared() for p in model.parameters()
        ),
        # Tensors on an accelerator are shared by handle, never moved to host
        # shared memory, and is_shared() is always True for CUDA tensors.
        "accelerator tensors": "shared through device handles; share_memory_() is a no-op",
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(shared_memory_tensor())
