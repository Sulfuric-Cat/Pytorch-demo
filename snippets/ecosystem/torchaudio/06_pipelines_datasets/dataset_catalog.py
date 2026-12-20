"""Every dataset class and its arguments

From torch-tour torchaudio/06, Pipelines and datasets. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t06_pipelines_datasets.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import inspect
import re
from typing import Any

import torch
import torchaudio.datasets as D


def _datasets() -> dict[str, type]:
    """Every dataset class, by name."""
    return {
        "CMUARCTIC": D.CMUARCTIC,
        "CMUDict": D.CMUDict,
        "COMMONVOICE": D.COMMONVOICE,
        "DR_VCTK": D.DR_VCTK,
        "FluentSpeechCommands": D.FluentSpeechCommands,
        "GTZAN": D.GTZAN,
        "IEMOCAP": D.IEMOCAP,
        "LIBRISPEECH": D.LIBRISPEECH,
        "LIBRITTS": D.LIBRITTS,
        "LJSPEECH": D.LJSPEECH,
        "LibriLightLimited": D.LibriLightLimited,
        "LibriMix": D.LibriMix,
        "MUSDB_HQ": D.MUSDB_HQ,
        "QUESST14": D.QUESST14,
        "SPEECHCOMMANDS": D.SPEECHCOMMANDS,
        "Snips": D.Snips,
        "TEDLIUM": D.TEDLIUM,
        "VCTK_092": D.VCTK_092,
        "VoxCeleb1Identification": D.VoxCeleb1Identification,
        "VoxCeleb1Verification": D.VoxCeleb1Verification,
        "YESNO": D.YESNO,
    }


def dataset_catalog() -> list[dict[str, Any]]:
    """The constructor signature of each dataset, read with inspect (nothing is downloaded).

    Datasets without a `download` argument need the files fetched by hand:
    some require registration or a licence (Common Voice, IEMOCAP), others
    are generated from other corpora with a script (LibriMix).
    """
    rows = []
    for name, cls in _datasets().items():
        params = inspect.signature(cls).parameters
        # First docstring line, without Sphinx citation markup.
        doc = re.sub(r":cite:`[^`]*`|\*", "", (cls.__doc__ or "").strip()).splitlines()
        rows.append(
            {
                "dataset": name,
                "arguments": ", ".join(p for p in params if p != "self"),
                "can download": "download" in params,
                "is a torch Dataset": issubclass(cls, torch.utils.data.Dataset),
                "description": " ".join(doc[0].split()) if doc else "",
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(dataset_catalog())
