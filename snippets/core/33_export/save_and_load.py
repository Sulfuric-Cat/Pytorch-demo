"""Round trip: ep.module(), save and load

From torch-tour core/33, torch.export. Runs on its own; needs torch.

Generated from src/torch_tour/core/t33_export.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.export import Dim
from torch.export.pt2_archive import is_pt2_package


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.linear(x))


class TwoStage(nn.Module):
    """An encoder submodule and a head, to show unflattening."""

    def __init__(self) -> None:
        super().__init__()
        self.enc = Encoder()
        self.head = nn.Linear(8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.enc(x))


def save_and_load(note: str = "trained on synthetic data") -> dict[str, Any]:
    """Run the program as a module again, save it to a .pt2 file and load it back."""
    torch.manual_seed(0)
    model = TwoStage().eval()
    x = torch.randn(3, 4)
    ep = torch.export.export(model, (x,), dynamic_shapes={"x": {0: Dim("batch")}})
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "two_stage.pt2"
        # extra_files travel inside the archive: a place for labels or a config.
        torch.export.save(ep, path, extra_files={"notes.txt": note})
        size = path.stat().st_size
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
        # Loading needs no TwoStage class: the archive holds graph and weights.
        # Asking for an extra file means passing its name with an empty value.
        extra = {"notes.txt": ""}
        loaded = torch.export.load(path, extra_files=extra)
        # On Windows, torch 2.15's is_pt2_package returns False even for a
        # valid package: it splits zip entry names on os.path.sep, a backslash
        # there, while zip names always use "/".
        recognised = is_pt2_package(str(path))
    runnable = loaded.module()
    bigger = torch.randn(7, 4)
    return {
        "type(ep.module())": type(ep.module()).__name__,
        "file size in bytes": size,
        "is a zip file with these entries": names,
        "is_pt2_package": recognised,
        "extra file read back": extra["notes.txt"],
        "loaded equals original": torch.allclose(runnable(x), model(x)),
        "loaded works at another batch size": torch.allclose(runnable(bigger), model(bigger)),
        "state_dict keys survive": list(loaded.state_dict) == list(model.state_dict()),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(save_and_load())
