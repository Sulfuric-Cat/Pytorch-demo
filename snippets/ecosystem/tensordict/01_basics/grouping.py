"""group_by: split rows by the value of an entry

From torch-tour tensordict/01, TensorDict basics: batch size, keys, indexing. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t01_basics.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch


def grouping(n: int = 10, groups: int = 3, seed: int = 0) -> dict[str, Any]:
    """group_by gathers the rows that share a value, like a SQL GROUP BY.

    Each group is a TensorDict of its rows, in their original order. Useful to
    compute per-task or per-episode statistics from one flat batch.
    """
    g = torch.Generator().manual_seed(seed)
    td = tensordict.TensorDict(
        task=torch.randint(0, groups, (n,), generator=g),
        reward=torch.arange(float(n)),
        batch_size=[n],
    )
    # One call instead of a mask per value: the rows are gathered once and
    # the groups are views of that gathered copy. The group sizes are read on
    # the host, so this belongs in eager code, not inside torch.compile.
    values, parts = tensordict.group_by(td, "task")
    return {
        "task column": td["task"].tolist(),
        "values (sorted unique)": values.tolist(),
        "rewards per group": {
            int(v): p["reward"].tolist() for v, p in zip(values, parts, strict=True)
        },
        "mean reward per group": {
            int(v): float(p["reward"].mean()) for v, p in zip(values, parts, strict=True)
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(grouping())
