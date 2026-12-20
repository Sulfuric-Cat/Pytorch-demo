"""TensorCollection, assert_close, print options, timeit, expand_right

From torch-tour tensordict/01, TensorDict basics: batch size, keys, indexing. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t01_basics.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import logging
from typing import Any

import tensordict
import tensordict.utils as td_utils
import torch


def _rollout(envs: int = 3, steps: int = 4, obs_dim: int = 5, seed: int = 0) -> Any:
    """A tiny rollout: `envs` environments times `steps` time steps."""
    g = torch.Generator().manual_seed(seed)
    return tensordict.TensorDict(
        obs=torch.randn(envs, steps, obs_dim, generator=g),
        action=torch.randint(0, 3, (envs, steps), generator=g),
        reward=torch.randn(envs, steps, 1, generator=g),
        next={"obs": torch.randn(envs, steps, obs_dim, generator=g)},
        batch_size=[envs, steps],
    )


def utilities(repeat: int = 50) -> dict[str, Any]:
    """Helpers that make tensordict code easier to test, read and profile."""
    td = _rollout()
    out: dict[str, Any] = {
        # TensorCollection is the common base of TensorDict and TensorClass
        # subclasses; is_tensor_collection also recognises @tensorclass types.
        "isinstance(td, TensorCollection)": isinstance(td, tensordict.TensorCollection),
        "isinstance(td, TensorDictBase)": isinstance(td, tensordict.TensorDictBase),
        "is_tensor_collection(td)": tensordict.is_tensor_collection(td),
        "is_tensor_collection(tensor)": tensordict.is_tensor_collection(torch.zeros(1)),
    }
    floats = td.select("obs", "reward")
    tensordict.assert_close(floats, floats.clone())
    out["assert_close(td, td.clone())"] = "passes"
    try:
        tensordict.assert_close(floats, floats + 1e-3)
    except AssertionError as err:
        out["assert_close(td, td + 1e-3)"] = "AssertionError: " + str(err).splitlines()[0]

    # set_printoptions is a context manager: the defaults come back after it.
    default_repr = repr(td["next"])
    with tensordict.set_printoptions(compact=False, show_device=False):
        detailed = repr(td["next"])
        inside = tensordict.get_printoptions()["compact"]
    out["repr, default (compact)"] = default_repr
    out["repr with compact=False"] = detailed
    out["compact inside / after"] = (inside, tensordict.get_printoptions()["compact"])

    # timeit accumulates named timings in a class-level registry and reports
    # them through the "tensordict" logger. Capture that logger briefly
    # instead of letting it print, and restore it afterwards.
    timeit = td_utils.timeit
    lines: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(record.getMessage())

    logger = logging.getLogger("tensordict")
    saved = (logger.handlers[:], logger.level)
    try:
        timeit.erase()
        for _ in range(repeat):
            with timeit("tour/reshape"):
                td.reshape(-1)
            with timeit("tour/clone"):
                td.clone()
        logger.handlers = [_Collect()]
        logger.setLevel(logging.INFO)
        timeit.print()
    finally:
        logger.handlers = saved[0]
        logger.setLevel(saved[1])
        timeit.erase()
    out["timeit.print()"] = [line for line in lines if line.startswith("tour/")]

    # expand_right broadcasts by adding dims on the right (torch broadcasting
    # adds them on the left): a per-sample weight times a per-sample feature map.
    weight = torch.arange(3.0)
    out["expand_right((3,), (3, 2, 4)).shape"] = list(
        td_utils.expand_right(weight, (3, 2, 4)).shape
    )
    out["expand_as_right((3,), x of (3, 2)).shape"] = list(
        td_utils.expand_as_right(weight, torch.zeros(3, 2)).shape
    )
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(utilities())
