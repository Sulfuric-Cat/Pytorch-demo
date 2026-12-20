"""Video: temporal subsampling and per-clip randomness

From torch-tour torchvision/03, TVTensors: boxes, masks, keypoints and video. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t03_tv_tensors.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

import torch
import torchvision.transforms.v2 as v2
import torchvision.transforms.v2.functional as F
import torchvision.tv_tensors as tv_tensors


def moving_square_video(frames: int = 24, size: int = 64) -> torch.Tensor:
    """A uint8 video of shape (frames, 3, size, size): a square crossing a gradient."""
    ramp = torch.linspace(0, 255, size).round().to(torch.uint8)
    video = torch.zeros(frames, 3, size, size, dtype=torch.uint8)
    video[:, 2] = ramp.view(1, 1, size)  # blue gradient left to right
    side = size // 4
    for f in range(frames):
        x = int((size - side) * f / max(frames - 1, 1))
        video[f, 0, size // 2 - side // 2 : size // 2 + side // 2, x : x + side] = 255
    return video


@contextlib.contextmanager
def seeded(seed: int) -> Iterator[None]:
    """Seed torch's global generator for a block, then restore it.

    v2 transforms draw their random parameters from the global generator and
    take no `generator` argument. `fork_rng` saves and restores its state, so a
    demo is reproducible without changing randomness for anything else.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        yield


def video_subsample(num_samples: int = 6, frames: int = 24) -> dict[str, Any]:
    """`UniformTemporalSubsample` picks evenly spaced frames from a `Video`.

    Video models take a fixed number of frames, while clips have any length.
    Spatial transforms on a Video draw their parameters once per clip, so every
    frame gets the same crop; drawing per frame would make the clip jitter.
    """
    video = tv_tensors.Video(moving_square_video(frames=frames, size=64))
    picked = v2.UniformTemporalSubsample(num_samples)(video)
    # Recover which frames were picked from the square's position, which moves
    # monotonically with time.
    first_column = (picked[:, 0, 32] == 255).float().argmax(dim=-1)
    all_columns = (video[:, 0, 32] == 255).float().argmax(dim=-1)
    indices = [int((all_columns == c).nonzero()[0]) for c in first_column.tolist()]
    with seeded(0):
        cropped = v2.RandomResizedCrop(48, scale=(0.3, 0.6))(picked)
    functional = F.uniform_temporal_subsample(video, num_samples)
    return {
        "input shape (T, C, H, W)": tuple(video.shape),
        "output shape": tuple(picked.shape),
        "frame indices picked": indices,
        "frames": picked,
        "frames after one RandomResizedCrop": cropped,
        "output type": type(cropped).__name__,
        "functional gives the same frames": bool(torch.equal(functional, picked)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(video_subsample())
