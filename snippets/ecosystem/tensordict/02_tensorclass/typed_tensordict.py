"""TypedTensorDict: declared fields on a real TensorDict

From torch-tour tensordict/02, tensorclass, TypedTensorDict and non-tensor data. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t02_tensorclass.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import torch


def typed_tensordict(missing_field: bool = False) -> dict[str, Any]:
    """A TensorDict subclass with a schema: attribute access, checks and inheritance.

    Unlike a TensorClass it *is* a TensorDictBase, so `state["eta"]`,
    `**state` and code that expects a TensorDict keep working.
    from_tensordict gives typed access to existing data without copying it.
    Marked experimental in the docs.
    """

    class State(tensordict.TypedTensorDict):
        pos: torch.Tensor
        vel: torch.Tensor
        # A default for a field that a pipeline might not fill.
        mask: torch.Tensor = None

    # Inheritance adds fields to those of the parent.
    class ChargedState(State):
        charge: torch.Tensor

    out: dict[str, Any] = {}
    fields = {"pos": torch.zeros(4, 2), "vel": torch.ones(4, 2), "charge": torch.ones(4)}
    if missing_field:
        fields.pop("vel")
    try:
        state = ChargedState(**fields, batch_size=[4])
    except TypeError as err:
        out["constructor"] = f"TypeError: {err}"
        state = ChargedState(
            pos=torch.zeros(4, 2), vel=torch.ones(4, 2), charge=torch.ones(4), batch_size=[4]
        )
    out["repr"] = repr(state)
    out["state.vel is state['vel']"] = state.vel is state["vel"]
    out["isinstance(state, TensorDictBase)"] = isinstance(state, tensordict.TensorDictBase)
    out["unfilled default: state.get('mask')"] = repr(state.get("mask"))
    out["state[1:3] type"] = type(state[1:3]).__name__
    out["{**state} keys"] = list({**state})
    try:
        ChargedState(
            pos=torch.zeros(4, 2),
            vel=torch.zeros(4, 2),
            charge=torch.zeros(4),
            spin=torch.zeros(4),
            batch_size=[4],
        )
    except TypeError as err:
        out["an undeclared field"] = f"TypeError: {err}"
    plain = tensordict.TensorDict(pos=torch.zeros(4, 2), vel=torch.zeros(4, 2), batch_size=[4])
    view = State.from_tensordict(plain)
    out["from_tensordict shares memory"] = view.pos.data_ptr() == plain["pos"].data_ptr()
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(typed_tensordict())
