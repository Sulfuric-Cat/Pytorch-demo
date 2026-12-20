"""TensorDictParams: a TensorDict that a Module registers

From torch-tour tensordict/06, Functional calls, vmap, compile and sharing between processes. Runs on its own; needs tensordict, torch.

Generated from src/torch_tour/ecosystem/tensordict/t06_interop.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import tensordict
import tensordict.nn as tdn
from torch import nn


def params_module() -> dict[str, Any]:
    """A plain TensorDict attribute is invisible to parameters(), state_dict() and to().

    TensorDictParams registers its leaves, so an optimizer trains them and a
    checkpoint saves them. With no_convert=True they are registered as
    buffers instead: right for a target network that is copied, not trained.
    """

    class Agent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.online = nn.Linear(2, 1)
            # A frozen copy of the online weights, saved with the agent.
            target = tensordict.TensorDict.from_module(self.online).detach().clone()
            self.target = tdn.TensorDictParams(target, no_convert=True)
            self.plain = tensordict.TensorDict.from_module(self.online).detach().clone()

    agent = Agent()
    stacked = tensordict.from_modules(nn.Linear(2, 1), nn.Linear(2, 1), as_module=True)
    return {
        "named_parameters()": [n for n, _ in agent.named_parameters()],
        "named_buffers()": [n for n, _ in agent.named_buffers()],
        "state_dict() keys": list(agent.state_dict()),
        "the plain TensorDict attribute appears": any("plain" in k for k in agent.state_dict()),
        "from_modules(..., as_module=True)": (
            type(stacked).__name__,
            list(stacked.batch_size),
            [n for n, _ in stacked.named_parameters()],
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(params_module())
