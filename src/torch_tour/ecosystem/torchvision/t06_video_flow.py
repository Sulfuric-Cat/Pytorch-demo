"""torchvision/06 · Video and optical-flow models.

Video classifiers see a clip, not a picture: their input has a time axis, and
each architecture mixes space and time differently (full 3-D convolutions,
2-D plus 1-D factorised ones, separable ones, or attention over space-time
patches). Optical-flow models such as RAFT take two frames and predict where
every pixel moved. This topic builds each model with random weights, shows the
input layouts and size limits, and runs RAFT on two shifted synthetic frames;
pretrained RAFT weights (a few MB) are behind the download switch.

Docs: https://docs.pytorch.org/vision/stable/models.html#video-classification
      https://docs.pytorch.org/vision/stable/models.html#optical-flow
      https://docs.pytorch.org/vision/stable/auto_examples/others/plot_optical_flow.html
"""

from __future__ import annotations

import time
from typing import Any

import torch

from torch_tour.data import moving_square_video
from torch_tour.ecosystem.torchvision.t01_transforms import scene, seeded
from torch_tour.env import Unavailable, optional_import
from torch_tour.registry import Api, Topic, demo

models = optional_import("torchvision.models")
optical_flow = optional_import("torchvision.models.optical_flow")
F = optional_import("torchvision.transforms.v2.functional")
utils = optional_import("torchvision.utils")

_V = "torchvision.models.video"
_O = "torchvision.models.optical_flow"

TOPIC = Topic(
    id="torchvision/06",
    title="Video and optical-flow models",
    summary=(
        "The video classifiers (R3D, MC3, R(2+1)D, S3D, MViT, Swin3D) built with random "
        "weights and their input limits, the video preprocessing preset that turns "
        "(T, C, H, W) clips into (C, T, H, W) batches, and RAFT predicting the motion "
        "between two shifted frames, refined step by step and drawn with flow_to_image."
    ),
    requires=("lib:torchvision",),
    apis=(
        Api(f"{_V}.r3d_18"),
        Api(f"{_V}.mc3_18"),
        Api(f"{_V}.r2plus1d_18"),
        Api(f"{_V}.s3d"),
        Api(f"{_V}.mvit_v1_b"),
        Api(f"{_V}.mvit_v2_s"),
        Api(f"{_V}.swin3d_t"),
        Api(f"{_V}.swin3d_s"),
        Api(f"{_V}.swin3d_b"),
        Api(f"{_V}.R3D_18_Weights"),
        Api(f"{_V}.MC3_18_Weights"),
        Api(f"{_V}.R2Plus1D_18_Weights"),
        Api(f"{_V}.S3D_Weights"),
        Api(f"{_V}.MViT_V1_B_Weights"),
        Api(f"{_V}.MViT_V2_S_Weights"),
        Api(f"{_V}.Swin3D_T_Weights"),
        Api(f"{_V}.Swin3D_S_Weights"),
        Api(f"{_V}.Swin3D_B_Weights"),
        Api(f"{_O}.raft_small"),
        Api(f"{_O}.raft_large"),
        Api(f"{_O}.Raft_Small_Weights"),
        Api(f"{_O}.Raft_Large_Weights"),
        Api("torchvision.models.get_model"),
        Api("torchvision.models.get_model_weights"),
        Api("torchvision.utils.flow_to_image"),
    ),
    docs=(
        "https://docs.pytorch.org/vision/stable/models.html#video-classification",
        "https://docs.pytorch.org/vision/stable/models.html#optical-flow",
        "https://docs.pytorch.org/vision/stable/auto_examples/others/plot_optical_flow.html",
    ),
)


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


def flow_models() -> dict[str, str]:
    """The optical-flow builders and their weights enums."""
    return {"raft_small": "Raft_Small_Weights", "raft_large": "Raft_Large_Weights"}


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


@demo(
    "Video classifiers with random weights",
    slow=True,
    fast={"names": ("r3d_18", "swin3d_t"), "frames": 4, "size": 32},
)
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


@demo("The video preprocessing preset")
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


def _frame_pair(dx: int, dy: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Frame 2 is frame 1 moved by (dx, dy): a pixel at (x, y) in frame 1 is at
    # (x + dx, y + dy) in frame 2, so the true flow is (dx, dy) everywhere
    # except where the shift uncovered new pixels at the border.
    first = scene(size)["image"]
    second = F.affine(first, angle=0.0, translate=[dx, dy], scale=1.0, shear=[0.0, 0.0])
    return first, second


def _endpoint_errors(flows: list[torch.Tensor], dx: int, dy: int, margin: int) -> list[float]:
    # End-point error: mean distance between predicted and true flow vectors,
    # away from the border band where the truth is unknown.
    truth = torch.tensor([dx, dy], dtype=torch.float32).view(1, 2, 1, 1)
    inner = (slice(None), slice(None), slice(margin, -margin), slice(margin, -margin))
    return [float((f - truth)[inner].norm(dim=1).mean()) for f in flows]


@demo("RAFT on two shifted frames", slow=True, fast={"num_flow_updates": 2})
def raft_flow(dx: int = 6, dy: int = -3, num_flow_updates: int = 6, size: int = 128) -> dict:
    """Run RAFT small with random weights on a frame pair with a known motion.

    RAFT returns one flow field per refinement step (`num_flow_updates`); the
    last is the answer. With random weights the fields are noise, which makes
    the colour coding of `flow_to_image` easy to compare with the ground truth
    (hue = direction, saturation = speed). Height and width must be multiples
    of 8 and at least 128, or the correlation pyramid has nothing to pool.
    """
    first, second = _frame_pair(dx, dy, size)
    weights = optical_flow.Raft_Small_Weights.DEFAULT
    # The preset converts both frames to float in [-1, 1].
    a, b = weights.transforms()(first.unsqueeze(0), second.unsqueeze(0))
    with seeded(0):
        net = optical_flow.raft_small(weights=None).eval()
    with torch.inference_mode():
        flows = net(a, b, num_flow_updates=num_flow_updates)
    truth = torch.tensor([dx, dy], dtype=torch.float32).view(2, 1, 1).expand(2, size, size)
    return {
        "frame 1": first,
        "frame 2": second,
        "true flow": utils.flow_to_image(truth),
        "predicted flow (random weights)": utils.flow_to_image(flows[-1][0]),
        "number of returned flows": len(flows),
        "flow shape": tuple(flows[-1].shape),
        "end-point error per update": _endpoint_errors(flows, dx, dy, margin=16),
    }


@demo("Pretrained RAFT (downloads weights)", slow=True)
def pretrained_flow(
    dx: int = 6, dy: int = -3, model: str = "raft_small", download: bool = False
) -> dict[str, Any]:
    """The same frame pair through RAFT with weights trained on FlyingChairs and Things.

    The end-point error now falls with every refinement step: RAFT starts from
    zero flow and adds a correction per update, so more updates trade time for
    accuracy.
    """
    weights = models.get_model_weights(model).DEFAULT
    assert type(weights).__name__ == flow_models()[model]
    # Check the switch before anything touches the network.
    if not download:
        raise Unavailable(
            f"This downloads {weights.meta['_file_size']:.1f} MB of weights for {model}.",
            "Switch 'download' on to fetch them into the torch hub cache.",
        )
    first, second = _frame_pair(dx, dy, 128)
    a, b = weights.transforms()(first.unsqueeze(0), second.unsqueeze(0))
    net = models.get_model(model, weights=weights).eval()
    with torch.inference_mode():
        flows = net(a, b, num_flow_updates=12)
    mean = flows[-1][0, :, 16:-16, 16:-16].mean(dim=(1, 2))
    return {
        "weights": str(weights),
        "predicted flow": utils.flow_to_image(flows[-1][0]),
        "mean predicted (dx, dy)": [round(v, 2) for v in mean.tolist()],
        "end-point error per update": _endpoint_errors(flows, dx, dy, margin=16),
    }
