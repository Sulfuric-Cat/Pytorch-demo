"""Video classifiers with random weights

From torch-tour torchvision/06, Video and optical-flow models. Runs on its own; needs torch, torchvision.

Generated from src/torch_tour/ecosystem/torchvision/t06_video_flow.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator
from typing import Any

import torch
import torchvision.models as models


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


def video_models() -> dict[str, tuple[str, str]]:
    """Every video classifier: its weights enum and how it mixes space and time."""
    return {
        "r3d_18": ("R3D_18_Weights", "3-D convolutions everywhere"),
        "mc3_18": ("MC3_18_Weights", "3-D convolutions early, 2-D later (mixed)"),
        "r2plus1d_18": ("R2Plus1D_18_Weights", "2-D spatial then 1-D temporal convolutions"),
        "s3d": ("S3D_Weights", "separable 3-D convolutions with feature gating"),
        "mvit_v1_b": ("MViT_V1_B_Weights", "multiscale vision transformer"),
        "mvit_v2_s": ("MViT_V2_S_Weights", "multiscale vision transformer v2"),
        "swin3d_t": ("Swin3D_T_Weights", "shifted-window attention over space-time patches"),
        "swin3d_s": ("Swin3D_S_Weights", "shifted-window attention, small"),
        "swin3d_b": ("Swin3D_B_Weights", "shifted-window attention, base"),
    }


def _input_shape(name: str, frames: int, size: int) -> tuple[int, int, int, int, int]:
    """(batch, channels, time, height, width) that the model accepts.

    The metadata of the default weights records the minimum spatial and temporal
    size. MViT's positional embeddings are fixed to 16x224x224, so for MViT the
    minimum is also the only size that works.
    """
    meta = models.get_model_weights(name).DEFAULT.meta
    t = max(frames, meta.get("min_temporal_size") or 1)
    h, w = (max(size, m) for m in meta["min_size"])
    if name.startswith("mvit"):
        t, h, w = 16, 224, 224
    return (1, 3, t, h, w)


def video_classifiers(
    names: tuple[str, ...] = ("r3d_18", "mc3_18", "r2plus1d_18", "s3d", "swin3d_t"),
    frames: int = 8,
    size: int = 112,
) -> list[dict[str, Any]]:
    """Build each video model (`weights=None`) and classify one random clip.

    Video models take (batch, channels, time, height, width): channels before
    time, unlike the (time, channels, H, W) layout of a decoded clip. All of
    them output 400 logits, the Kinetics-400 classes their weights were
    trained on.
    """
    rows = []
    for name in names:
        enum, idea = video_models()[name]
        shape = _input_shape(name, frames, size)
        with seeded(0):
            net = models.get_model(name, weights=None).eval()
        # Random pixels are enough: speed and shapes do not depend on content.
        clip = torch.rand(shape)
        start = time.perf_counter()
        with torch.inference_mode():
            logits = net(clip)
        # The weights enum is only read for its metadata; nothing is downloaded.
        weights_enum = models.get_model_weights(name)
        meta = weights_enum.DEFAULT.meta
        rows.append(
            {
                "model": name,
                "weights": enum,
                "enum matches": weights_enum.__name__ == enum,
                "idea": idea,
                "input (B, C, T, H, W)": str(shape),
                "output": str(tuple(logits.shape)),
                "params (M)": round(sum(p.numel() for p in net.parameters()) / 1e6, 2),
                "GFLOPS (metadata)": meta.get("_ops"),
                "Kinetics acc@1 (metadata)": next(iter(meta["_metrics"].values()))["acc@1"],
                "eval ms": round(1000 * (time.perf_counter() - start)),
            }
        )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(video_classifiers())
