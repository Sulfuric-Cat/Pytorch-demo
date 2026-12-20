"""Out-of-range policies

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


def policies(start: int = 30, spacing: int = 6) -> dict[str, Any]:
    """What a sampler does when a clip would run past the end of the video.

    With `sampling_range_end` set to the last frame, late clips run out of
    frames. "repeat_last" pads with the last valid frame, "wrap" restarts
    from the clip's first frame, "error" raises.
    """
    clip = enc.VideoEncoder(moving_square_video(frames=48, size=32), frame_rate=24).to_tensor("mp4")
    decoder = dec.VideoDecoder(clip)
    rows = []
    for policy in ("repeat_last", "wrap", "error"):
        try:
            batch = samplers.clips_at_regular_indices(
                decoder,
                num_clips=2,
                num_frames_per_clip=5,
                num_indices_between_frames=spacing,
                sampling_range_start=start,
                sampling_range_end=48,
                policy=policy,
            )
            # Frame indices recovered from timestamps (24 fps).
            frames = (batch.pts_seconds * 24).round().int().tolist()
            rows.append({"policy": policy, "clip 0 frames": frames[0], "clip 1 frames": frames[1]})
        except ValueError as err:
            rows.append({"policy": policy, "clip 0 frames": f"ValueError: {str(err)[:90]}"})
    return {"rows": rows}


if __name__ == "__main__":
    from pprint import pprint

    pprint(policies())
