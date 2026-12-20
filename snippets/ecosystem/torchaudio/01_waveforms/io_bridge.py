"""torchaudio.load and save: the torchcodec bridge

From torch-tour torchaudio/01, Waveforms, I/O bridge and resampling. Runs on its own; needs torch, torchaudio, torchcodec.

Generated from src/torch_tour/ecosystem/torchaudio/t01_waveforms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
import tempfile
import warnings
from pathlib import Path
from typing import Any

import torch
import torchaudio
import torchcodec.decoders as codec_decoders


def io_bridge(frame_offset: int = 8000, num_frames: int = 400) -> dict[str, Any]:
    """Save and load through torchaudio, and see that torchcodec does the work.

    The old parameters still parse, but those torchcodec cannot honour only
    raise a warning: `normalize=False` no longer returns integers, and
    `bits_per_sample` / `encoding` do not choose the stored sample format.
    New code should call torchcodec's AudioDecoder and AudioEncoder directly.
    """
    sample_rate = 16000
    t = torch.arange(sample_rate) / sample_rate
    stereo = 0.5 * torch.stack([torch.sin(2 * math.pi * 440 * t), torch.sin(2 * math.pi * 660 * t)])
    rows = []
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for ext in ("wav", "flac", "mp3", "ogg"):
            path = Path(folder) / f"tone.{ext}"
            # The file extension picks the format, as in AudioEncoder.to_file.
            torchaudio.save(path, stereo, sample_rate)
            loaded, rate = torchaudio.load(path)
            rows.append(
                {
                    "file": path.name,
                    "bytes": path.stat().st_size,
                    "loaded shape": tuple(loaded.shape),
                    "rate": rate,
                    "dtype": str(loaded.dtype),
                    "max abs error": round(
                        float((loaded[:, :sample_rate] - stereo).abs().max()), 5
                    ),
                }
            )
        wav = Path(folder) / "tone.wav"
        part, _ = torchaudio.load(wav, frame_offset=frame_offset, num_frames=num_frames)
        last, _ = torchaudio.load(wav, channels_first=False)
        torchaudio.save_with_torchcodec(Path(folder) / "direct.flac", stereo, sample_rate)
        direct, _ = torchaudio.load_with_torchcodec(Path(folder) / "direct.flac")
        same_as_torchcodec = torch.equal(
            torchaudio.load(wav)[0], codec_decoders.AudioDecoder(wav).get_all_samples().data
        )
        # Legacy arguments that are accepted but ignored, with a warning.
        torchaudio.load(wav, normalize=False)
        torchaudio.save(Path(folder) / "legacy.wav", stereo, sample_rate, bits_per_sample=8)
        legacy_format = codec_decoders.AudioDecoder(
            Path(folder) / "legacy.wav"
        ).metadata.sample_format
        with open(wav, "rb") as handle:
            from_handle, _ = torchaudio.load(handle)
    messages = sorted({str(w.message).split(".")[0] for w in caught})
    return {
        "rows": rows,
        "facts": {
            f"load(frame_offset={frame_offset}, num_frames={num_frames}) shape": tuple(part.shape),
            "load(channels_first=False) shape": tuple(last.shape),
            "load from an open file handle shape": tuple(from_handle.shape),
            "load_with_torchcodec round trip shape": tuple(direct.shape),
            "torchaudio.load equals torchcodec AudioDecoder": same_as_torchcodec,
            "save(bits_per_sample=8) actually stored": legacy_format,
        },
        "warnings": messages,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(io_bridge())
