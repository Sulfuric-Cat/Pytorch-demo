"""state_dict and load_state_dict

From torch-tour core/19, Module anatomy, containers and hooks. Runs on its own; needs torch.

Generated from src/torch_tour/core/t19_module.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch
from torch import nn
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present


class Block(nn.Module):
    """Linear + activation, used to build nested models for the traversal demos."""

    def __init__(self, n_in: int, n_out: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_in, n_out)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.linear(x))


class Net(nn.Module):
    """A small nested model: two blocks, a normalization layer and a head."""

    def __init__(self, n_in: int = 4, hidden: int = 8, n_out: int = 2) -> None:
        super().__init__()
        self.body = nn.Sequential(Block(n_in, hidden), Block(hidden, hidden))
        self.norm = nn.BatchNorm1d(hidden)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(self.body(x)))


class Counter(nn.Module):
    """A module with state that is not a tensor, saved through the extra-state hooks."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.linear(x)

    def get_extra_state(self) -> Any:
        # Whatever is returned here is stored in the state dict under "_extra_state".
        return {"calls": self.calls}

    def set_extra_state(self, state: Any) -> None:
        self.calls = state["calls"]


def state_dict_roundtrip(strict: bool = False, assign: bool = False) -> dict[str, Any]:
    """Save and restore a model, with a deliberately mismatched checkpoint.

    The checkpoint has no `head.bias` and has a stray key. `strict=False` loads
    what matches and reports the rest, which is how a pretrained body is loaded
    into a model with a new head. `strict=True` raises, but only at the end: the
    matching tensors have been copied by then, so a caught error leaves the
    model half loaded.
    """
    g = torch.Generator().manual_seed(0)
    source, target = Net(), Net()
    with torch.no_grad():
        for p in source.parameters():
            p.copy_(torch.randn(p.shape, generator=g))
    state = source.state_dict()
    out: dict[str, Any] = {
        "type(state_dict)": type(state).__name__,
        "keys": list(state),
        # The state dict holds references, not copies: clone it (or save it to
        # disk) before training on, or the "checkpoint" follows the live weights.
        "state_dict shares memory with the model": (
            state["head.weight"].data_ptr() == source.head.weight.data_ptr()
        ),
    }

    # Checkpoints saved from a DataParallel / DDP wrapper carry a "module." prefix.
    wrapped = OrderedDict((f"module.{k}", v) for k, v in state.items())
    consume_prefix_in_state_dict_if_present(wrapped, "module.")
    out["keys equal after consume_prefix"] = list(wrapped) == list(state)

    broken = OrderedDict(state)
    del broken["head.bias"]
    broken["stray.weight"] = torch.zeros(1)
    try:
        result = target.load_state_dict(broken, strict=strict, assign=assign)
        out["missing_keys"] = result.missing_keys
        out["unexpected_keys"] = result.unexpected_keys
    except RuntimeError as err:
        # The error names every mismatch. It is raised after the copy loop.
        out["error"] = str(err).splitlines()[0]
        out["error lists"] = [line.strip() for line in str(err).splitlines()[1:]]
    out["weights equal after load"] = bool(torch.equal(target.head.weight, source.head.weight))
    # assign=False copies values into the existing parameters, so optimizers that
    # hold those parameters keep working. assign=True puts the checkpoint's
    # tensors into the module instead: no copy, and the checkpoint's dtype and
    # device win, but the model now aliases the checkpoint.
    out["parameter aliases the checkpoint tensor"] = (
        target.head.weight.data_ptr() == broken["head.weight"].data_ptr()
    )

    # Non-tensor state travels through get_extra_state / set_extra_state.
    counter = Counter()
    counter(torch.zeros(1, 2))
    counter(torch.zeros(1, 2))
    fresh = Counter()
    fresh.load_state_dict(counter.state_dict())
    out["Counter state_dict keys"] = list(counter.state_dict())
    out["calls restored through set_extra_state"] = fresh.calls
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(state_dict_roundtrip())
