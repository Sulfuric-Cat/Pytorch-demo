"""Copy or share? tensor, as_tensor, from_numpy, frombuffer

From torch-tour core/01, Tensor creation, dtypes and devices. Runs on its own; needs numpy, torch.

Generated from src/torch_tour/core/t01_tensor_creation.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def copy_or_share() -> list[dict[str, Any]]:
    """Which constructors copy their input, shown by changing the input afterwards.

    Sharing memory avoids a copy, but then a write on either side shows up on
    the other. Knowing which call does which prevents silent data corruption.
    """
    rows = []

    def check(call: str, make, source: Any) -> None:
        t = make(source)
        before = t[0].item()
        source[0] = 99  # mutate the original after the tensor was created
        rows.append(
            {
                "call": call,
                "shares memory": t[0].item() == 99,
                "value before": before,
                "value after": t[0].item(),
            }
        )

    array = lambda: np.array([1, 2, 3])  # noqa: E731  (a fresh source for each check)

    # torch.tensor always copies.
    check("torch.tensor(ndarray)", torch.tensor, array())
    # as_tensor shares when the dtype and device already match...
    check("torch.as_tensor(ndarray)", torch.as_tensor, array())
    # ...and must copy when they do not.
    to_float = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    check("torch.as_tensor(ndarray, dtype=float32)", to_float, array())
    # from_numpy always shares.
    check("torch.from_numpy(ndarray)", torch.from_numpy, array())
    # frombuffer shares any object with the buffer protocol.
    from_bytes = lambda b: torch.frombuffer(b, dtype=torch.uint8)  # noqa: E731
    check("torch.frombuffer(bytearray, dtype=uint8)", from_bytes, bytearray([1, 2, 3]))
    # Python lists are always copied.
    check("torch.tensor(list)", torch.tensor, [1, 2, 3])
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(copy_or_share())
