"""Indexing and slicing

From torch-tour torchcodec/01, Video decoding. Runs on its own; needs torch, torchcodec.

Generated from src/torch_tour/ecosystem/torchcodec/t01_video_decoding.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchcodec.decoders as dec
import torchcodec.encoders as enc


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


def make_clip(
    frames: int = 48, size: int = 64, fps: int = 24, keyframe_every: int = 12
) -> torch.Tensor:
    """Encode the synthetic moving-square video into MP4 bytes (a 1-D uint8 tensor).

    `keyframe_every` sets the GOP size (FFmpeg's "g" option): a decoder can
    only start decoding at a keyframe, so this decides how far a seek may have
    to decode before it reaches the frame you asked for.
    """
    video = moving_square_video(frames=frames, size=size)
    # crf 18 is close to visually lossless for H.264, so the decoded frames
    # are recognisably the frames that went in.
    return enc.VideoEncoder(video, frame_rate=fps).to_tensor(
        "mp4", crf=18, extra_options={"g": keyframe_every}
    )


def indexing(index: int = 5, start: int = 0, stop: int = 48, step: int = 6) -> dict[str, Any]:
    """A decoder behaves like a read-only sequence of frames.

    `decoder[i]` (VideoDecoder.__getitem__) returns a bare uint8 tensor of
    shape (C, H, W); a slice returns a stacked (N, C, H, W) tensor. Neither
    carries timestamps: use the get_* methods when you need them.
    """
    clip = make_clip()
    decoder = dec.VideoDecoder(clip)
    one = decoder[index]
    many = decoder[start:stop:step]
    last = decoder[-1]
    return {
        "frames": many,
        "titles": [f"[{i}]" for i in range(start, min(stop, len(decoder)), step)],
        "facts": {
            "len(decoder)": len(decoder),
            f"decoder[{index}]": f"{type(one).__name__} {tuple(one.shape)} {one.dtype}",
            f"decoder[{start}:{stop}:{step}]": f"{tuple(many.shape)}",
            "decoder[-1] equals decoder[len - 1]": bool(
                torch.equal(last, decoder[len(decoder) - 1])
            ),
            # FFmpeg produces HWC pixels; NCHW is a permuted view of them, so
            # no copy is made but the tensor is not contiguous.
            "decoder[0].is_contiguous()": decoder[0].is_contiguous(),
            "decoder[0].stride()": tuple(decoder[0].stride()),
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(indexing())
