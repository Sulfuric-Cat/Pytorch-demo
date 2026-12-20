"""The model zoo: parameter counts without allocating weights

From torch-tour torchaudio/04, Models, losses and alignment. Runs on its own; needs torch, torchaudio.

Generated from src/torch_tour/ecosystem/torchaudio/t04_models.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch
import torchaudio.models as M
from torch import nn


def _count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _factories() -> dict[str, Callable[..., nn.Module]]:
    """Every fixed-configuration factory, by name (the same list as FACTORIES)."""
    return {
        "wav2vec2_base": M.wav2vec2_base,
        "wav2vec2_large": M.wav2vec2_large,
        "wav2vec2_large_lv60k": M.wav2vec2_large_lv60k,
        "wav2vec2_xlsr_300m": M.wav2vec2_xlsr_300m,
        "wav2vec2_xlsr_1b": M.wav2vec2_xlsr_1b,
        "wav2vec2_xlsr_2b": M.wav2vec2_xlsr_2b,
        "hubert_base": M.hubert_base,
        "hubert_large": M.hubert_large,
        "hubert_xlarge": M.hubert_xlarge,
        "hubert_pretrain_base": M.hubert_pretrain_base,
        "hubert_pretrain_large": M.hubert_pretrain_large,
        "hubert_pretrain_xlarge": M.hubert_pretrain_xlarge,
        "wavlm_base": M.wavlm_base,
        "wavlm_large": M.wavlm_large,
        "conv_tasnet_base": M.conv_tasnet_base,
        "hdemucs_low": M.hdemucs_low,
        "hdemucs_medium": M.hdemucs_medium,
        "hdemucs_high": M.hdemucs_high,
        "emformer_rnnt_base": M.emformer_rnnt_base,
        "squim_objective_base": M.squim_objective_base,
        "squim_subjective_base": M.squim_subjective_base,
    }


def model_zoo() -> list[dict[str, Any]]:
    """Build every full-size factory on the meta device and count its parameters.

    Under `torch.device("meta")` parameters get a shape but no storage, so even
    the 2-billion-parameter XLS-R model costs nothing to build. The HuBERT
    pretraining factories read tensor values in their constructor, which a
    meta tensor does not have; that failure is reported, not hidden.
    """
    rows = []
    for name, factory in _factories().items():
        kwargs: dict[str, Any] = {}
        if name.startswith("hdemucs"):
            kwargs["sources"] = ["drums", "bass", "other", "vocals"]
        if name == "emformer_rnnt_base":
            kwargs["num_symbols"] = 4097
        start = time.perf_counter()
        try:
            with torch.device("meta"):
                model = factory(**kwargs)
        except Exception as err:
            rows.append({"factory": name, "error": str(err).splitlines()[0][:80]})
            continue
        params = _count(model)
        rows.append(
            {
                "factory": name,
                "class": type(model).__name__,
                "parameters (M)": round(params / 1e6, 2),
                # float32 weights: 4 bytes each.
                "float32 size (MB)": round(params * 4 / 2**20),
                "build on meta (ms)": round(1000 * (time.perf_counter() - start), 1),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(model_zoo())
