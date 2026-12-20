"""TensorDictModule and TensorDictSequential: modules wired by keys

From torch-tour tensordict/05, tensordict.nn modules and distributions. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t05_nn.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import tensordict.nn as tdn
import torch
from torch import nn


def _value_net(hidden: int = 8) -> Any:
    """obs -> hidden -> value, as three keyed modules in a sequence."""
    Mod = tdn.TensorDictModule
    return tdn.TensorDictSequential(
        Mod(nn.Linear(3, hidden), in_keys=["obs"], out_keys=["hidden"]),
        Mod(nn.Tanh(), in_keys=["hidden"], out_keys=[("features", "act")]),
        Mod(nn.Linear(hidden, 1), in_keys=[("features", "act")], out_keys=["value"]),
    )


def _flow(seq: Any) -> list[tuple[str, list[Any], list[Any]]]:
    """(name, in_keys, out_keys) of each module of a sequence, for the diagram."""
    rows = []
    for m in seq.module:
        inner = getattr(m, "module", m)
        rows.append((type(inner).__name__, list(m.in_keys), list(m.out_keys)))
    return rows


def modules_and_keys(batch: int = 4, selected: str = "all") -> dict[str, Any]:
    """Each module names what it reads and writes; a sequence chains them by name.

    The sequence's in_keys are the keys no earlier module produces, its
    out_keys everything produced. `selected_out_keys` trims what is
    returned, and select_subsequence cuts the graph down to the modules
    needed for given outputs.
    """
    seq = _value_net()
    td = tensordict.TensorDict(obs=torch.randn(batch, 3), batch_size=[batch])
    out = seq(td.clone())
    trimmed = tdn.TensorDictSequential(*seq.module, selected_out_keys=["value"])
    sub = seq.select_subsequence(out_keys=["hidden"])
    result: dict[str, Any] = {
        "flow": _flow(seq),
        "seq.in_keys": seq.in_keys,
        "seq.out_keys": seq.out_keys,
        "keys of seq(td)": list(out.keys(True, True)),
        "selected_out_keys=['value']: keys": list(trimmed(td.clone()).keys(True, True)),
        "select_subsequence(out_keys=['hidden']): modules": len(sub.module),
    }
    # A TensorDictModule also takes tensors: by keyword (named after the key)
    # or positionally, and then returns tensors instead of a TensorDict.
    first = seq.module[0]
    result["module(obs=tensor) returns"] = type(first(obs=td["obs"])).__name__
    result["module(tensor) shape"] = list(first(td["obs"]).shape)
    # Writes go into the input TensorDict: modules add keys, they do not copy.
    shared = td.clone()
    result["seq(td) returns the same object"] = seq(shared) is shared
    if selected != "all":
        # A dotted name stands for a nested key: "features.act" is ("features", "act").
        key = tuple(selected.split(".")) if "." in selected else selected
        result[f"select_subsequence(out_keys=['{selected}'])"] = _flow(
            seq.select_subsequence(out_keys=[key])
        )
    return result


if __name__ == "__main__":
    from pprint import pprint

    pprint(modules_and_keys())
