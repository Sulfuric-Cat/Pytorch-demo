"""Converting back: to_dict, to_pytree, to_namedtuple, to_struct_array

From torch-tour tensordict/01, TensorDict basics: batch size, keys, indexing. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t01_basics.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch


def converting_back() -> dict[str, Any]:
    """The exits mirror the entrances, so a TensorDict can be handed to code that expects plain types."""
    td = tensordict.TensorDict(x=torch.arange(3.0), y={"z": torch.ones(3, 2)}, batch_size=[3])
    as_dict = td.to_dict()
    tree = td.to_pytree()
    nt = td.to_namedtuple()
    flat = td.flatten_keys("_")
    arr = flat.to_struct_array()
    return {
        "to_dict()": {k: type(v).__name__ for k, v in as_dict.items()},
        "to_pytree() types": {k: type(v).__name__ for k, v in tree.items()},
        "to_namedtuple() fields": list(type(nt)._fields),
        "to_namedtuple().y.z shape": list(nt.y.z.shape),
        # Structured arrays have no nesting, hence flatten_keys first.
        "to_struct_array() dtype": str(arr.dtype),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(converting_back())
