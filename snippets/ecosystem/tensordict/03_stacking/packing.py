"""pack and PackLayout: every leaf in one feature tensor

From torch-tour tensordict/03, Stacking, lazy stacks and variable-size data. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t03_stacking.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch


def packing(rows: int = 5) -> dict[str, Any]:
    """pack flattens and concatenates all leaves into (*batch, F); the layout undoes it.

    An MLP wants one feature vector per row, but observations arrive as
    several named entries. pack builds that vector in one copy, in a key
    order that depends only on the set of keys, and PackLayout.unpack turns
    model outputs of the same width back into named entries. The layout is
    hashable and compares by value, so torch.compile can treat it as a constant.
    """
    td = tensordict.TensorDict(
        pos=torch.zeros(rows),
        vel=torch.ones(rows, 3),
        sensors={"lidar": torch.full((rows, 2), 2.0)},
        batch_size=[rows],
    )
    # Columns follow the sorted leaf keys, so two tensordicts with the same
    # keys always pack into the same column order, whatever their insertion order.
    flat, layout = td.pack()
    # unpack only needs the trailing feature dim to match: any leading batch
    # (here the first two rows) comes back as the batch size.
    back = layout.unpack(flat[:2])
    same_layout = td.clone().pack()[1]
    return {
        "flat shape": list(flat.shape),
        "flat[0]": flat[0].tolist(),
        "layout type": type(layout).__name__,
        "layout.keys (column order)": list(layout.keys),
        "layout.offsets": list(layout.offsets),
        "layout.numel": layout.numel,
        "unpack(flat[:2]) batch_size": list(back.batch_size),
        "unpack(flat[:2]) keys": list(back.keys(True, True)),
        "equal layouts hash equal": hash(layout) == hash(same_layout) and layout == same_layout,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(packing())
