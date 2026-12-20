"""The four clip samplers

From torch-tour torchcodec/03, Video encoding, clip samplers and decoder transforms. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t03_encoding_samplers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchcodec.decoders as dec
import torchcodec.encoders as enc
import torchcodec.samplers as samplers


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


def clip_samplers(
    num_clips: int = 3,
    frames_per_clip: int = 4,
    index_spacing: int = 2,
    seconds_spacing: float = 0.25,
    seconds_between_clip_starts: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Index samplers step in frames; timestamp samplers step in seconds.

    "regular" spreads clip starts evenly; "random" draws them uniformly. The
    random samplers use torch's global generator (they take no generator
    argument), so the seed is set inside fork_rng to leave the caller's
    random state untouched.
    """
    clip = enc.VideoEncoder(moving_square_video(frames=96, size=48), frame_rate=24).to_tensor("mp4")
    decoder = dec.VideoDecoder(clip)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        results = {
            "clips_at_regular_indices": samplers.clips_at_regular_indices(
                decoder,
                num_clips=num_clips,
                num_frames_per_clip=frames_per_clip,
                num_indices_between_frames=index_spacing,
            ),
            "clips_at_random_indices": samplers.clips_at_random_indices(
                decoder,
                num_clips=num_clips,
                num_frames_per_clip=frames_per_clip,
                num_indices_between_frames=index_spacing,
            ),
            # Without num_clips: as many clips as fit at this spacing.
            "clips_at_regular_timestamps": samplers.clips_at_regular_timestamps(
                decoder,
                seconds_between_clip_starts=seconds_between_clip_starts,
                num_frames_per_clip=frames_per_clip,
                seconds_between_frames=seconds_spacing,
            ),
            "clips_at_random_timestamps": samplers.clips_at_random_timestamps(
                decoder,
                num_clips=num_clips,
                num_frames_per_clip=frames_per_clip,
                seconds_between_frames=seconds_spacing,
            ),
        }
    pts = {name: batch.pts_seconds for name, batch in results.items()}
    first = results["clips_at_regular_indices"]
    return {
        "pts": pts,
        "duration": decoder.metadata.duration_seconds,
        "shapes": {name: tuple(batch.data.shape) for name, batch in results.items()},
        # (clips, frames per clip, C, H, W): the first clip, frame by frame.
        "first clip": first.data[0],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(clip_samplers())
