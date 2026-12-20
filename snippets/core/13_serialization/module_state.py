"""state_dict and load_state_dict

From torch-tour core/13, Serialization and interop. Runs on its own; needs torch.

Generated from src/torch_tour/core/t13_serialization.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import io
import warnings
from typing import Any

import torch
from torch import nn

SER = torch.serialization


def _save_bytes(obj: Any) -> io.BytesIO:
    buffer = io.BytesIO()
    torch.save(obj, buffer)
    buffer.seek(0)
    return buffer


def _error(err: Exception, limit: int = 110) -> str:
    """The first line of an error message, prefixed with its type."""
    first = str(err).strip().splitlines()[0] if str(err).strip() else ""
    return f"{type(err).__name__}: {first[:limit]}"


def _unsafe(obj: Any) -> list[str]:
    return SER.get_unsafe_globals_in_checkpoint(_save_bytes(obj))


class _Net(nn.Module):
    def __init__(self, batchnorm: bool = True) -> None:
        super().__init__()
        # BatchNorm adds running statistics (buffers) to the state. The
        # training demo leaves it out: on a busy CPU each tiny call is slow.
        norm = nn.BatchNorm1d(8) if batchnorm else nn.Identity()
        self.body = nn.Sequential(nn.Linear(3, 8), norm, nn.ReLU(), nn.Dropout(0.2))
        self.head = nn.Linear(8, 1)
        # A buffer is state that is not trained: it is saved in the state_dict.
        self.register_buffer("seen", torch.zeros((), dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen += x.shape[0]
        return self.head(self.body(x))


def module_state() -> dict[str, Any]:
    """What a state_dict contains, and the ways loading it can go.

    Saving `model.state_dict()` instead of the model object is the
    recommended form: it is plain tensors in an OrderedDict, loads with
    `weights_only=True`, and does not depend on the class still living at
    the same import path.
    """
    model = _Net()
    # A non-persistent buffer follows .to() like any buffer but is left out of
    # the state_dict: for caches that can be recomputed.
    model.register_buffer("scratch", torch.zeros(4), persistent=False)
    sd = model.state_dict()
    out: dict[str, Any] = {
        "keys": list(sd),
        "non-persistent buffer 'scratch' included": "scratch" in sd,
        # The values are detached references to the live parameters.
        "sd['head.weight'] shares memory with the parameter": sd["head.weight"].data_ptr()
        == model.head.weight.data_ptr(),
        "sd['head.weight'].requires_grad": sd["head.weight"].requires_grad,
        "whole module, weights_only load": _error(_try_load(model), 40),
        "globals a whole-module file needs": _unsafe(model),
    }

    # Loading copies values into the existing parameters, in place.
    target = _Net()
    before = target.head.weight
    target.load_state_dict(sd)
    out["after load: same Parameter object"] = target.head.weight is before
    out["after load: values equal"] = bool(torch.equal(target.head.weight, model.head.weight))

    # strict=True (default) refuses missing or extra keys; strict=False reports them.
    partial = {k: v for k, v in sd.items() if not k.startswith("head.")} | {"extra": torch.ones(1)}
    try:
        _Net().load_state_dict(partial)
    except RuntimeError as err:
        out["strict load of a partial dict"] = _error(err, 50)
    result = _Net().load_state_dict(partial, strict=False)
    out["strict=False: missing_keys"] = result.missing_keys
    out["strict=False: unexpected_keys"] = result.unexpected_keys
    try:
        nn.Linear(8, 2).load_state_dict({"weight": torch.ones(1, 8), "bias": torch.ones(1)})
    except RuntimeError as err:
        out["shape mismatch"] = str(err).splitlines()[1].strip()[:80]

    # A model built on the meta device has no memory. Copying into it is a
    # no-op (with a warning); assign=True puts the loaded tensors in instead.
    with torch.device("meta"):
        empty = _Net()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")
        empty.load_state_dict(sd)
    out["meta model, plain load: device"] = str(empty.head.weight.device)
    empty.load_state_dict(sd, assign=True)
    out["meta model, assign=True: device"] = str(empty.head.weight.device)
    out["assign=True keeps nn.Parameter and requires_grad"] = (
        isinstance(empty.head.weight, nn.Parameter) and empty.head.weight.requires_grad
    )
    out["assign=True uses the loaded tensor's memory"] = (
        empty.head.weight.data_ptr() == sd["head.weight"].data_ptr()
    )
    return out


def _try_load(obj: Any) -> Exception:
    try:
        torch.load(_save_bytes(obj))
    except Exception as err:
        return err
    return RuntimeError("loaded")


if __name__ == "__main__":
    from pprint import pprint

    pprint(module_state())
