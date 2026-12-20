"""The video preprocessing preset

From torch-tour torchvision/06, Video and optical-flow models. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t06_video_flow.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchvision.models as models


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


def video_preprocessing(model: str = "r3d_18", frames: int = 16) -> dict[str, Any]:
    """`weights.transforms()` for video: resize, crop, normalise, and reorder axes.

    A decoded clip is (T, C, H, W) uint8. The preset returns (C, T, H, W) float,
    the layout the models want after batching; forgetting the permute gives a
    shape error at best and nonsense at worst when T happens to be 3.
    """
    weights = models.get_model_weights(model).DEFAULT
    preset = weights.transforms()
    clip = moving_square_video(frames=frames, size=96)
    # The preset takes the decoded layout, so no permute is needed before it.
    ready = preset(clip)
    return {
        "weights": str(weights),
        "preset": repr(preset).replace("\n", " "),
        "decoded clip (T, C, H, W)": (tuple(clip.shape), str(clip.dtype)),
        "after the preset (C, T, H, W)": (tuple(ready.shape), str(ready.dtype)),
        "first frames before": clip[:4],
        "first frames after (channel 0, per frame)": ready[0, :4],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(video_preprocessing())
