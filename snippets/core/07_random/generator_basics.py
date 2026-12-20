"""torch.Generator: a random stream you own

From torch-tour core/07, Random numbers and reproducibility. Runs on its own; needs torch.

Generated from src/torch_tour/core/t07_random.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch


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


def generator_basics(seed: int = 42, n: int = 4) -> dict[str, Any]:
    """Seed, snapshot, rewind and clone a generator.

    A generator is a small state machine. Every sampler advances the state of
    the generator it is given, so two generators with the same state produce
    the same numbers no matter what the rest of the program does.
    """
    g = torch.Generator().manual_seed(seed)
    first = torch.rand(n, generator=g)

    # A snapshot of the full internal state (for the CPU Mersenne Twister this
    # is a few kilobytes, far more than the seed).
    state = g.get_state()
    second = torch.rand(n, generator=g)
    # Rewinding replays the stream from the snapshot: useful to resume a
    # training run in the middle of an epoch with the same shuffling.
    g.set_state(state)
    replay = torch.rand(n, generator=g)

    # An independent copy that continues from the same point.
    twin = g.clone_state()
    from_g, from_twin = torch.rand(n, generator=g), torch.rand(n, generator=twin)

    # seed() picks a seed from the operating system's entropy and returns it,
    # so even an "unseeded" run can log the number that reproduces it.
    fresh = torch.Generator()
    entropy_seed = fresh.seed()

    # A generator lives on one device and only serves samplers on that device.
    device = pick_device()
    on_device = torch.Generator(device=device).manual_seed(seed)
    return {
        "first draw": first,
        "second draw": second,
        "after set_state(snapshot)": replay,
        "replay equals second draw": bool(torch.equal(replay, second)),
        "clone_state() twin draws the same": bool(torch.equal(from_g, from_twin)),
        "g.initial_seed()": g.initial_seed(),
        "state tensor": f"{tuple(state.shape)} {state.dtype}",
        "seed() from OS entropy": entropy_seed,
        "fresh.initial_seed() == that seed": fresh.initial_seed() == entropy_seed,
        "g.device": str(g.device),
        f"Generator(device='{device.type}') draw": torch.rand(
            n, generator=on_device, device=device
        ).cpu(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(generator_basics())
