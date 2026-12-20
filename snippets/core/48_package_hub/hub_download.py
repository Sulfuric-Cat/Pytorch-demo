"""Downloading real weights (off unless you switch it on)

From torch-tour core/48, Packaging and hub. Runs on its own; needs torch.

Generated from src/torch_tour/core/t48_package_hub.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import io
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.hub
import torch.utils.model_zoo


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


# A 5 MB file from the torchvision model zoo; its name carries a hash prefix.
SMALL_WEIGHTS_URL = "https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth"


def hub_download(download: bool = False, url: str = SMALL_WEIGHTS_URL) -> dict[str, Any]:
    """Fetch a published checkpoint from the internet into a temporary cache.

    Off by default: tests and the notebook never touch the network unless the
    reader asks for it.
    """
    if not download:
        raise Unavailable(
            "Downloading is switched off.",
            "Turn on the download switch to fetch a 5 MB checkpoint.",
        )
    with tempfile.TemporaryDirectory() as tmp:
        # model_dir overrides <hub_dir>/checkpoints for this call only, so the
        # real cache is left alone and the file is deleted afterwards.
        with contextlib.redirect_stdout(io.StringIO()):
            state = torch.hub.load_state_dict_from_url(
                url, model_dir=tmp, check_hash=True, progress=False, weights_only=True
            )
        size = sum(p.stat().st_size for p in Path(tmp).iterdir())
    return {
        "url": url,
        "tensors": len(state),
        "parameters": sum(t.numel() for t in state.values()),
        "first keys": list(state)[:4],
        "file size (MB)": round(size / 1e6, 2),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(hub_download())
