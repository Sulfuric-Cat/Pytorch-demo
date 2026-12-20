"""YESNO: download and read a tiny dataset

From torch-tour torchaudio/06, Pipelines and datasets. Runs on its own; needs torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t06_pipelines_datasets.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torchaudio.datasets as D


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def yesno(download: bool = False, index: int = 0) -> dict[str, Any]:
    """60 recordings of one man saying eight Hebrew words for "yes" or "no".

    Each item is (waveform, sample_rate, labels), labels being the eight
    yes/no answers encoded in the file name. Files go to data/torchaudio/
    (gitignored). Reading uses torchaudio.load, hence torchcodec.
    """
    root = Path("data") / "torchaudio"
    present = (root / "waves_yesno").is_dir()
    if not download and not present:
        raise Unavailable(
            "YESNO is not downloaded (4.7 MB).",
            "Switch on 'download' to fetch it into data/torchaudio/.",
        )
    root.mkdir(parents=True, exist_ok=True)
    # download=True on an existing copy would fetch the archive again.
    dataset = D.YESNO(root, download=download and not present)
    waveform, sample_rate, labels = dataset[index]
    return {
        "items": len(dataset),
        "waveform": waveform[0],
        "sample_rate": sample_rate,
        "labels": labels,
        "seconds": round(waveform.shape[-1] / sample_rate, 2),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(yesno())
