"""A TensorClass: named fields with a batch size

From torch-tour tensordict/02, tensorclass, TypedTensorDict and non-tensor data. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t02_tensorclass.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch


def tensorclass_basics(batch: int = 4, index: int = 1) -> dict[str, Any]:
    """Subclass TensorClass and annotate fields: you get a dataclass that indexes like a TensorDict.

    Methods live next to the data, editors autocomplete the fields, and every
    TensorDict operation (indexing, stacking, to(device), memmap) works on the
    whole instance. A field annotated `str` is stored as non-tensor data.
    """

    # Defined inside the demo because tensordict is optional: a module-level
    # subclass would need the library just to import this file.
    class Images(tensordict.TensorClass):
        pixels: torch.Tensor
        label: torch.Tensor
        source: str

        def brightness(self) -> torch.Tensor:
            # Methods see the batch like any tensor code would.
            return self.pixels.mean((-2, -1))

    g = torch.Generator().manual_seed(0)
    data = Images(
        pixels=torch.rand(batch, 8, 8, generator=g),
        label=torch.arange(batch),
        source="synthetic",
        batch_size=[batch],
    )
    one = data[index]
    stacked = torch.stack([data, data])
    out: dict[str, Any] = {
        "repr": repr(data),
        "data[index] type and label": (type(one).__name__, int(one.label)),
        "data[index].source": one.source,
        "brightness() shape": list(data.brightness().shape),
        "torch.stack([data, data]).batch_size": list(stacked.batch_size),
        "torch.cat([data, data]).batch_size": list(torch.cat([data, data]).batch_size),
        "data.reshape(2, -1).pixels.shape": list(data.reshape(2, -1).pixels.shape)
        if batch % 2 == 0
        else "batch is odd: reshape(2, -1) impossible",
        # A TensorClass subclass is a TensorCollection; to_tensordict exposes
        # the underlying TensorDict and from_tensordict wraps one back.
        "isinstance(data, TensorCollection)": isinstance(data, tensordict.TensorCollection),
        "to_tensordict() type": type(data.to_tensordict()).__name__,
        "from_tensordict round trip": type(Images.from_tensordict(data.to_tensordict())).__name__,
    }
    try:
        Images(
            pixels=torch.zeros(batch, 8, 8),
            label=torch.arange(batch + 1),
            source="x",
            batch_size=[batch],
        )
    except RuntimeError as err:
        out["a field with the wrong batch dim"] = f"RuntimeError: {str(err).splitlines()[0]}"
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(tensorclass_basics())
