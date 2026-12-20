"""Conversions: to, float, double, half and the torch.__future__ flags

From torch-tour core/19, Module anatomy, containers and hooks. Runs on its own; needs torch.

Generated from src/torch_tour/core/t19_module.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def pick_device(prefer: str | None = None) -> torch.device:
    """Best device for a demo.

    `torch.accelerator` is the device-agnostic API: it reports whichever of
    cuda / mps / xpu / mtia this build and machine support, so the same code
    runs everywhere without an if-chain over backends.
    """
    if prefer and prefer != "auto":
        device = torch.device(prefer)
        if device.type != "cpu" and not _device_usable(device.type):
            raise Unavailable(
                f"Device {prefer!r} is not available on this machine.",
                "Choose 'auto' or 'cpu'.",
            )
        return device
    if torch.accelerator.is_available():
        return torch.accelerator.current_accelerator()  # type: ignore[return-value]
    return torch.device("cpu")


def _device_usable(kind: str) -> bool:
    if kind == "cuda":
        return torch.cuda.is_available()
    if kind == "mps":
        return torch.backends.mps.is_available()
    if kind == "xpu":
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    return acc is not None and acc.type == kind


def conversions(device: str = "auto") -> dict[str, Any]:
    """Move and cast a module, and see whether its Parameter objects survive.

    An optimizer keeps references to the Parameter objects it was given. By
    default a conversion changes them in place, so the references stay valid.
    The `torch.__future__` flags change that mechanism.
    """
    target = pick_device(device)
    model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    weight = model[0].weight
    out: dict[str, Any] = {"device picked": str(target)}

    # Module.to changes the module in place and returns it (unlike Tensor.to,
    # which returns a new tensor and leaves the original alone).
    out["model.to(...) returns the same module"] = model.to(target) is model
    out["weight device after to(device)"] = str(model[0].weight.device)
    model.cpu()
    casts = {}
    for name in ("double", "half", "bfloat16", "float"):
        getattr(model, name)()
        casts[f".{name}()"] = str(model[0].weight.dtype).removeprefix("torch.")
    out["dtype casts"] = casts
    # Casts skip integer buffers: BatchNorm's batch counter stays int64.
    out["num_batches_tracked dtype after the casts"] = str(model[1].num_batches_tracked.dtype)
    out[".to(torch.float64) casts too"] = str(model.to(torch.float64)[0].weight.dtype)
    # Module.type takes a type or its name, an older spelling of the same cast.
    out[".type(torch.float32)"] = str(model.type(torch.float32)[0].weight.dtype)
    out["default: same Parameter object after all conversions"] = model[0].weight is weight

    saved = (
        torch.__future__.get_overwrite_module_params_on_conversion(),
        torch.__future__.get_swap_module_params_on_conversion(),
    )
    try:
        # overwrite: build new Parameter objects. Anything that kept the old
        # ones (an optimizer created earlier) is now training stale tensors.
        torch.__future__.set_overwrite_module_params_on_conversion(True)
        before = model[0].weight
        model.double()
        out["overwrite flag: same Parameter object"] = model[0].weight is before
        out["overwrite flag: old object keeps old dtype"] = str(before.dtype)
        torch.__future__.set_overwrite_module_params_on_conversion(False)

        # swap: exchange the contents of the old and new tensor objects with
        # torch.utils.swap_tensors, so the identity is kept and no `.data`
        # assignment is involved. It takes precedence over the overwrite flag.
        torch.__future__.set_swap_module_params_on_conversion(True)
        before = model[0].weight
        model.float()
        out["swap flag: same Parameter object"] = model[0].weight is before
        out["swap flag: dtype"] = str(before.dtype)
    finally:
        # Process-wide flags: always put them back.
        torch.__future__.set_overwrite_module_params_on_conversion(saved[0])
        torch.__future__.set_swap_module_params_on_conversion(saved[1])

    # to_empty moves the structure without copying values. It is the only way
    # off the meta device, whose tensors have no data to copy.
    skeleton = nn.Linear(3, 3, device="meta")
    out["meta module -> to_empty(device='cpu')"] = str(
        skeleton.to_empty(device="cpu").weight.device
    )
    # share_memory moves every tensor to shared memory for multiprocessing.
    out["share_memory(): weight.is_shared()"] = nn.Linear(2, 2).share_memory().weight.is_shared()
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(conversions())
