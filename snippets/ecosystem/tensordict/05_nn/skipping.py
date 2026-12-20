"""set_skip_existing: do not recompute what is already there

From torch-tour tensordict/05, tensordict.nn modules and distributions. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t05_nn.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import tensordict.nn as tdn
import torch


def skipping(precomputed: bool = True) -> dict[str, Any]:
    """With skip_existing on, a module whose out_keys are all present returns at once.

    Typical use: a value network whose output was already computed during
    data collection is not run again in the loss. The counter below shows
    how many times each module actually ran.
    """
    calls = {"encoder": 0, "head": 0}

    def counted(name: str, fn: Any) -> Any:
        def run(x: torch.Tensor) -> torch.Tensor:
            calls[name] += 1
            return fn(x)

        return run

    seq = tdn.TensorDictSequential(
        tdn.TensorDictModule(counted("encoder", torch.tanh), in_keys=["obs"], out_keys=["h"]),
        tdn.TensorDictModule(
            counted("head", lambda h: h.sum(-1)), in_keys=["h"], out_keys=["value"]
        ),
    )
    td = tensordict.TensorDict(obs=torch.randn(3, 2), batch_size=[3])
    if precomputed:
        # As if an earlier pass (data collection) had already stored "h".
        td["h"] = torch.zeros(3, 2)
    out: dict[str, Any] = {"skip_existing() outside": tdn.skip_existing()}
    with tdn.set_skip_existing(True):
        out["skip_existing() inside"] = tdn.skip_existing()
        seq(td)
    out["calls with skip_existing on"] = dict(calls)
    calls.update(encoder=0, head=0)
    seq(td.exclude("value"))
    out["calls with it off (the default)"] = dict(calls)
    out["skip_existing() after the block"] = tdn.skip_existing()
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(skipping())
