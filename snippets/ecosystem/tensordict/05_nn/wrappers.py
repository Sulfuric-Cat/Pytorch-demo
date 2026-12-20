"""Wrapping functions and classes as tensordict modules

From torch-tour tensordict/05, tensordict.nn modules and distributions. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t05_nn.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import tensordict.nn as tdn
import torch
from torch import nn


def wrappers() -> dict[str, Any]:
    """Five ways to bring existing code into a keyed pipeline.

    WrapModule takes a function from TensorDict to TensorDict (reshapes,
    bookkeeping), a TensorDictModuleWrapper subclass changes the forward of
    a module while keeping its keys and parameters, @dispatch lets a
    TensorDict function be called with tensors, @as_tensordict_module turns
    a plain function into a module, and TensorClassModuleBase types the
    input and output with tensorclasses.
    """
    out: dict[str, Any] = {}
    flatten = tdn.WrapModule(lambda td: td.reshape(-1), in_keys=[], out_keys=[])
    td = tensordict.TensorDict(x=torch.zeros(2, 3), batch_size=[2, 3])
    out["WrapModule(reshape(-1)) batch_size"] = list(flatten(td).batch_size)

    class TimesTen(tdn.TensorDictModuleWrapper):
        def forward(self, tensordict: Any) -> Any:
            tensordict = self.td_module(tensordict)
            tensordict["y"] = tensordict["y"] * 10
            return tensordict

    inner = tdn.TensorDictModule(nn.Linear(1, 1), in_keys=["x"], out_keys=["y"])
    wrapped = TimesTen(inner)
    out["TensorDictModuleWrapper keeps keys and parameters"] = (
        wrapped.in_keys,
        wrapped.out_keys,
        sum(p.numel() for p in wrapped.parameters()),
    )

    @tdn.dispatch(source=["x"], dest=["y"])
    def plus_ten(tensordict: Any) -> Any:
        tensordict["y"] = tensordict["x"] + 10
        return tensordict

    out["@dispatch called with a tensor"] = plus_ten(torch.zeros(2)).tolist()
    out["@dispatch called with a TensorDict"] = list(
        plus_ten(tensordict.TensorDict(x=torch.zeros(2))).keys()
    )

    @tdn.as_tensordict_module(in_keys=["a", "b"], out_keys=["total"])
    def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + b

    pair = tensordict.TensorDict(a=torch.ones(2), b=torch.full((2,), 2.0))
    out["@as_tensordict_module: td['total']"] = add(pair)["total"].tolist()

    class Doubler(tdn.TensorDictModuleBase):
        # A hand-written module only needs in_keys, out_keys and forward.
        def __init__(self) -> None:
            super().__init__()
            self.in_keys, self.out_keys = ["x"], ["double"]

        def forward(self, tensordict: Any) -> Any:
            tensordict["double"] = tensordict["x"] * 2
            return tensordict

    out["TensorDictModuleBase subclass"] = Doubler()(tensordict.TensorDict(x=torch.ones(1)))[
        "double"
    ].tolist()

    class Inputs(tensordict.TensorClass):
        a: torch.Tensor
        b: torch.Tensor

    class Outputs(tensordict.TensorClass):
        total: torch.Tensor

    class Adder(tdn.TensorClassModuleBase[Inputs, Outputs]):
        def forward(self, x: Inputs) -> Outputs:
            return Outputs(total=x.a + x.b, batch_size=x.batch_size)

    typed = Adder()(Inputs(a=torch.ones(2), b=torch.ones(2), batch_size=[2]))
    as_td = Adder().as_td_module()
    out["TensorClassModuleBase output"] = (type(typed).__name__, typed.total.tolist())
    out["as_td_module(): type, in_keys, out_keys"] = (
        type(as_td).__name__,
        as_td.in_keys,
        as_td.out_keys,
    )
    out["TensorClassModuleWrapper is what as_td_module returns"] = isinstance(
        as_td, tdn.TensorClassModuleWrapper
    )
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(wrappers())
