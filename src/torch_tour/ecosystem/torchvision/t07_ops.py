"""torchvision/07 · Operators: NMS, RoI, boxes, losses and layers.

`torchvision.ops` holds the building blocks that detection and segmentation
models are made of: non-maximum suppression to remove duplicate detections,
RoI pooling to cut fixed-size features out of a feature map, box arithmetic and
the IoU family of overlap measures and losses, the focal loss for imbalanced
classes, the feature pyramid, and a set of layers (deformable convolution,
DropBlock, stochastic depth, squeeze-and-excitation, frozen batch norm). Each
is shown on boxes and feature maps small enough to check by eye.

Docs: https://docs.pytorch.org/vision/stable/ops.html
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as nnf

from torch_tour.ecosystem.torchvision.t01_transforms import scene, seeded
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

ops = optional_import("torchvision.ops")
fpn_module = optional_import("torchvision.ops.feature_pyramid_network")

_O = "torchvision.ops"

TOPIC = Topic(
    id="torchvision/07",
    title="Operators: NMS, RoI, boxes, losses and layers",
    summary=(
        "Non-maximum suppression (plain and per class) with an IoU slider; IoU, GIoU, DIoU "
        "and CIoU and their losses as one box slides past another; box conversion, area, "
        "clipping and masks_to_boxes; the focal loss; RoI align and pool, their "
        "position-sensitive versions, the feature pyramid and multi-scale RoI align; and "
        "the detection layers."
    ),
    requires=("lib:torchvision",),
    apis=(
        Api(f"{_O}.nms"),
        Api(f"{_O}.batched_nms"),
        Api(f"{_O}.box_iou"),
        Api(f"{_O}.generalized_box_iou"),
        Api(f"{_O}.distance_box_iou"),
        Api(f"{_O}.complete_box_iou"),
        Api(f"{_O}.generalized_box_iou_loss"),
        Api(f"{_O}.distance_box_iou_loss"),
        Api(f"{_O}.complete_box_iou_loss"),
        Api(f"{_O}.box_area"),
        Api(f"{_O}.box_convert"),
        Api(f"{_O}.clip_boxes_to_image"),
        Api(f"{_O}.remove_small_boxes"),
        Api(f"{_O}.masks_to_boxes"),
        Api(f"{_O}.sigmoid_focal_loss"),
        Api(f"{_O}.roi_align"),
        Api(f"{_O}.roi_pool"),
        Api(f"{_O}.ps_roi_align"),
        Api(f"{_O}.ps_roi_pool"),
        Api(f"{_O}.RoIAlign"),
        Api(f"{_O}.RoIPool"),
        Api(f"{_O}.PSRoIAlign"),
        Api(f"{_O}.PSRoIPool"),
        Api(f"{_O}.MultiScaleRoIAlign"),
        Api(f"{_O}.FeaturePyramidNetwork"),
        Api(f"{_O}.Conv2dNormActivation"),
        Api(f"{_O}.Conv3dNormActivation"),
        Api(f"{_O}.DeformConv2d"),
        Api(f"{_O}.deform_conv2d"),
        Api(f"{_O}.DropBlock2d"),
        Api(f"{_O}.DropBlock3d"),
        Api(f"{_O}.drop_block2d"),
        Api(f"{_O}.drop_block3d"),
        Api(f"{_O}.SqueezeExcitation"),
        Api(f"{_O}.StochasticDepth"),
        Api(f"{_O}.stochastic_depth"),
        Api(f"{_O}.FrozenBatchNorm2d"),
        Api(f"{_O}.MLP"),
        Api(f"{_O}.Permute"),
    ),
    docs=("https://docs.pytorch.org/vision/stable/ops.html",),
)


def _candidates(seed: int, per_object: int = 6) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Jittered copies of the scene's boxes, as a detector's raw output would look.

    A detector proposes many overlapping boxes per object. The last object gets
    an extra cluster labelled with another class at the same place, which is
    where plain NMS and per-class NMS disagree.
    """
    g = torch.Generator().manual_seed(seed)
    truth = scene(128)["boxes"]
    labels = torch.tensor([0, 1, 2, 3])
    centres = torch.cat([truth, truth[2:]])
    boxes, scores, classes = [], [], []
    for box, label in zip(centres, labels, strict=True):
        size = (box[2:] - box[:2]).repeat(2)
        jitter = 0.1 * size * torch.randn(per_object, 4, generator=g)
        boxes.append(box + jitter)
        scores.append(torch.rand(per_object, generator=g) * 0.5 + 0.4)
        classes.append(torch.full((per_object,), int(label)))
    boxes = torch.cat(boxes)
    # Repair any box whose corners swapped under the jitter.
    boxes = torch.cat(
        [torch.minimum(boxes[:, :2], boxes[:, 2:]), torch.maximum(boxes[:, :2], boxes[:, 2:])],
        dim=1,
    )
    return boxes, torch.cat(scores), torch.cat(classes)


@demo("Non-maximum suppression")
def nms_demo(iou_threshold: float = 0.5, seed: int = 0) -> dict[str, Any]:
    """Keep the best box of each cluster and drop the boxes overlapping it.

    `nms` processes boxes in descending score order and discards any box whose
    IoU with an already kept box exceeds the threshold. `batched_nms` does the
    same per class (`idxs`), so a box can only suppress boxes of its own class:
    the two overlapping clusters of different classes both survive.
    """
    boxes, scores, classes = _candidates(seed)
    # nms returns indices into the input, best first, not a boolean mask.
    kept = ops.nms(boxes, scores, iou_threshold)
    kept_per_class = ops.batched_nms(boxes, scores, classes, iou_threshold)
    suppressed = torch.ones(len(boxes), dtype=torch.bool)
    suppressed[kept] = False
    return {
        "boxes": boxes,
        "scores": scores,
        "kept by nms": boxes[kept],
        "kept by batched_nms": boxes[kept_per_class],
        "suppressed by nms": boxes[suppressed],
        "candidates": len(boxes),
        "kept (nms)": len(kept),
        "kept (batched_nms)": len(kept_per_class),
        "kept indices are sorted by score": bool(torch.all(scores[kept][:-1] >= scores[kept][1:])),
    }


@demo("IoU variants and their losses")
def iou_variants(steps: int = 81, height_ratio: float = 1.0) -> dict[str, Any]:
    """Slide box B horizontally across box A and measure four overlap scores.

    IoU is zero for every non-overlapping pair, so it gives no gradient to a
    prediction that misses. GIoU subtracts the empty part of the enclosing box,
    DIoU the normalised centre distance, and CIoU also an aspect-ratio term; all
    three keep falling as the boxes move apart, which is why they make better
    regression losses (`*_loss` = 1 - score).
    """
    # The pairwise functions return an (N, M) matrix for N and M boxes; the
    # losses instead compare boxes1[i] with boxes2[i], hence expand_as below.
    a = torch.tensor([[40.0, 40.0, 80.0, 80.0]])
    h = 40 * height_ratio
    offsets = torch.linspace(-80, 80, steps)
    b = torch.stack(
        [40 + offsets, 60 - h / 2 + 0 * offsets, 80 + offsets, 60 + h / 2 + 0 * offsets], dim=1
    )
    scores = {
        "IoU": ops.box_iou(a, b)[0],
        "GIoU": ops.generalized_box_iou(a, b)[0],
        "DIoU": ops.distance_box_iou(a, b)[0],
        "CIoU": ops.complete_box_iou(a, b)[0],
    }
    expanded = a.expand_as(b)
    losses = {
        "GIoU loss": ops.generalized_box_iou_loss(expanded, b),
        "DIoU loss": ops.distance_box_iou_loss(expanded, b),
        "CIoU loss": ops.complete_box_iou_loss(expanded, b),
    }
    return {
        "offsets": offsets,
        "scores": scores,
        "losses": losses,
        "loss equals 1 - score": all(
            torch.allclose(losses[f"{k} loss"], 1 - scores[k], atol=1e-5)
            for k in ("GIoU", "DIoU", "CIoU")
        ),
    }


@demo("Box utilities")
def box_utilities(min_size: float = 20.0) -> dict[str, Any]:
    """Convert, measure, clip and filter boxes, and get boxes from masks.

    Note the off-by-one in `masks_to_boxes`: it returns the coordinates of the
    last mask pixel (inclusive), while the XYXY convention elsewhere treats x2
    and y2 as the edge after the last pixel.
    """
    sc = scene(128)
    boxes = sc["boxes"]
    from_masks = ops.masks_to_boxes(sc["masks"])
    # Two boxes partly outside the 128 x 128 image, as a regression head can produce.
    outside = torch.tensor([[-10.0, 100.0, 40.0, 150.0], [120.0, -5.0, 140.0, 30.0]])
    every = torch.cat([boxes, outside])
    clipped = ops.clip_boxes_to_image(every, (128, 128))
    return {
        "XYXY": boxes.tolist(),
        "XYWH (box_convert)": ops.box_convert(boxes, "xyxy", "xywh").tolist(),
        "CXCYWH (box_convert)": ops.box_convert(boxes, "xyxy", "cxcywh").tolist(),
        "box_area": ops.box_area(boxes).tolist(),
        "masks_to_boxes": from_masks.tolist(),
        "masks_to_boxes + 1 on x2, y2 equals the scene boxes": bool(
            torch.equal(from_masks + torch.tensor([0, 0, 1, 1]), boxes)
        ),
        "clip_boxes_to_image (the last two stuck out)": clipped.tolist(),
        f"remove_small_boxes(min_size={min_size}) keeps indices": ops.remove_small_boxes(
            clipped, min_size
        ).tolist(),
    }


@demo("Focal loss")
def focal_loss(gamma: float = 2.0, alpha: float = 0.25) -> dict[str, Any]:
    """`sigmoid_focal_loss` down-weights examples the model already gets right.

    In dense detection almost every anchor is easy background. Cross-entropy
    still spends most of its total on them; the factor (1 - p_t)^gamma shrinks
    their loss towards zero, and alpha balances the positive class.
    """
    p = torch.linspace(0.01, 0.99, 99)
    logits = torch.log(p / (1 - p))
    ones = torch.ones_like(p)
    curves = {"cross-entropy": nnf.binary_cross_entropy_with_logits(logits, ones, reduction="none")}
    for g in sorted({0.0, 1.0, gamma, 5.0}):
        curves[f"focal, gamma={g:g}"] = ops.sigmoid_focal_loss(logits, ones, alpha=alpha, gamma=g)
    # How much smaller the loss of a well-classified positive (p = 0.9) becomes.
    i = 89
    return {
        "p (probability of the true class)": p,
        "curves": curves,
        "loss ratio focal/CE at p=0.9": float(
            curves[f"focal, gamma={gamma:g}"][i] / curves["cross-entropy"][i]
        ),
        "focal with gamma=0 equals alpha * CE": bool(
            torch.allclose(curves["focal, gamma=0"], alpha * curves["cross-entropy"], atol=1e-6)
        ),
    }


@demo("RoI align and RoI pool")
def roi_pooling(output_size: int = 7, sampling_ratio: int = 2, aligned: bool = True) -> dict:
    """Cut a fixed-size feature patch out of the map for each box.

    `roi_pool` snaps the box to the feature grid and takes the maximum per bin,
    which shifts boxes by up to a pixel. `roi_align` samples bilinearly at exact
    positions (`sampling_ratio` points per bin side), and `aligned=True` adds
    the half-pixel shift that makes pixel centres line up. Boxes are given as
    (batch index, x1, y1, x2, y2) rows or as a list of per-image tensors.
    """
    sc = scene(128)
    features = (sc["image"].float() / 255).unsqueeze(0)
    boxes = [sc["boxes"]]
    align = ops.roi_align(
        features, boxes, output_size, sampling_ratio=sampling_ratio, aligned=aligned
    )
    pool = ops.roi_pool(features, boxes, output_size)
    # A feature map at stride 4 (as after a backbone's first stage): spatial_scale
    # maps image coordinates onto it.
    small = nnf.avg_pool2d(features, 4)
    align_small = ops.roi_align(
        small,
        boxes,
        output_size,
        spatial_scale=0.25,
        sampling_ratio=sampling_ratio,
        aligned=aligned,
    )
    rows = torch.cat([torch.zeros(3, 1), sc["boxes"]], dim=1)
    module = ops.RoIAlign(
        output_size, spatial_scale=1.0, sampling_ratio=sampling_ratio, aligned=aligned
    )
    return {
        "roi_align": align,
        "roi_pool": pool,
        "roi_align on the stride-4 map": align_small,
        "output shape (boxes, C, size, size)": tuple(align.shape),
        "RoIAlign module with (index, box) rows equals roi_align": bool(
            torch.allclose(module(features, rows), align)
        ),
        "RoIPool module equals roi_pool": bool(
            torch.equal(ops.RoIPool(output_size, 1.0)(features, rows), pool)
        ),
    }


@demo("Position-sensitive RoI pooling")
def position_sensitive(output_size: int = 3) -> dict[str, Any]:
    """In `ps_roi_align`/`ps_roi_pool` each output bin reads its own channel group.

    The input needs C_out * k * k channels for a k x k output. Bin (i, j) is
    pooled only from channel group i*k + j, so the network can learn separate
    "top-left part", "centre part" ... detectors (R-FCN). Filling channel c
    with the constant c makes the routing visible: bin (i, j) reads i*k + j.
    """
    k = output_size
    # expand() makes a view without copying: k*k constant channels of 32 x 32.
    features = (
        torch.arange(k * k, dtype=torch.float32).view(1, k * k, 1, 1).expand(1, k * k, 32, 32)
    )
    box = torch.tensor([[0.0, 4.0, 4.0, 28.0, 28.0]])
    align = ops.ps_roi_align(features, box, k, sampling_ratio=2)
    pool = ops.ps_roi_pool(features, box, k)
    return {
        "input channels": k * k,
        "output shape": tuple(align.shape),
        "ps_roi_align bins": align[0, 0],
        "ps_roi_pool bins": pool[0, 0],
        "PSRoIAlign module equals": bool(
            torch.equal(ops.PSRoIAlign(k, 1.0, 2)(features, box), align)
        ),
        "PSRoIPool module equals": bool(torch.equal(ops.PSRoIPool(k, 1.0)(features, box), pool)),
    }


@demo("Feature pyramid and multi-scale RoI align")
def pyramid(seed: int = 0) -> dict[str, Any]:
    """Merge backbone stages top-down, then pool each box from the level that suits it.

    `FeaturePyramidNetwork` turns maps with different channel counts into maps
    with one channel count, adding upsampled coarse maps to finer ones.
    `MultiScaleRoIAlign` assigns a box to level floor(4 + log2(sqrt(area) / 224))
    (clamped to the available levels): small boxes read fine maps, large boxes
    coarse ones. Filling level l with the constant l reveals the choice.
    """
    with seeded(seed):
        stages = {
            "s4": torch.rand(1, 16, 32, 32),
            "s8": torch.rand(1, 32, 16, 16),
            "s16": torch.rand(1, 64, 8, 8),
        }
        fpn = ops.FeaturePyramidNetwork(
            [16, 32, 64], out_channels=24, extra_blocks=fpn_module.LastLevelMaxPool()
        )
        merged = fpn(stages)
    # Constant maps at strides 4 to 32 of a 128-pixel image. The pooler infers
    # each map's scale from its size relative to the image size passed below.
    levels = {
        name: torch.full((1, 1, 128 // s, 128 // s), float(i))
        for i, (name, s) in enumerate([("p2", 4), ("p3", 8), ("p4", 16), ("p5", 32)], 2)
    }
    pooler = ops.MultiScaleRoIAlign(
        list(levels), output_size=3, sampling_ratio=2, canonical_scale=56, canonical_level=4
    )
    sides = torch.tensor([6.0, 12.0, 20.0, 32.0, 48.0, 64.0, 90.0, 120.0])
    boxes = torch.stack([4 + 0 * sides, 4 + 0 * sides, 4 + sides, 4 + sides], dim=1)
    pooled = pooler(levels, [boxes], [(128, 128)])
    chosen = [int(v) for v in pooled.mean(dim=(1, 2, 3)).round().tolist()]
    expected = [min(5, max(2, math.floor(4 + math.log2(s / 56 + 1e-6)))) for s in sides.tolist()]
    return {
        "FPN input shapes": {k: tuple(v.shape) for k, v in stages.items()},
        "FPN output shapes": {k: tuple(v.shape) for k, v in merged.items()},
        "box sides": sides.tolist(),
        "level chosen": chosen,
        "formula floor(4 + log2(side / 56))": expected,
        "boxes": boxes,
    }


@demo("Detection layers")
def layers() -> dict[str, Any]:
    """The layers in `torchvision.ops`, each on a small input, with a check of its contract."""
    with seeded(0):
        x = torch.rand(2, 8, 16, 16)
        rows = []
        modules = {
            "Conv2dNormActivation(8, 16, 3, stride=2)": ops.Conv2dNormActivation(8, 16, 3, 2),
            "Conv3dNormActivation(8, 16, 3)": ops.Conv3dNormActivation(8, 16, 3),
            "DeformConv2d(8, 16, 3, padding=1)": ops.DeformConv2d(8, 16, 3, padding=1),
            "SqueezeExcitation(8, 2)": ops.SqueezeExcitation(8, 2),
            "FrozenBatchNorm2d(8)": ops.FrozenBatchNorm2d(8),
            "DropBlock2d(p=0.2, block_size=3)": ops.DropBlock2d(0.2, 3),
            "DropBlock3d(p=0.2, block_size=3)": ops.DropBlock3d(0.2, 3),
            "StochasticDepth(p=0.5, 'row')": ops.StochasticDepth(0.5, "row"),
            "MLP(8, [32, 4])": ops.MLP(8, [32, 4]),
            "Permute([0, 2, 3, 1])": ops.Permute([0, 2, 3, 1]),
        }
        for name, m in modules.items():
            if "3d" in name:
                inp = x.unsqueeze(2).expand(2, 8, 4, 16, 16).contiguous()
            elif name.startswith("DeformConv2d"):
                # The offsets (2 per kernel tap per position) come from another
                # conv in a real model; zeros give an ordinary convolution.
                inp = (x, torch.zeros(2, 2 * 9, 16, 16))
            elif name.startswith("MLP"):
                inp = x.mean(dim=(2, 3))
            else:
                inp = x
            out = m(*inp) if isinstance(inp, tuple) else m(inp)
            rows.append(
                {
                    "layer": name,
                    "output shape": str(tuple(out.shape)),
                    "trainable parameters": sum(p.numel() for p in m.parameters()),
                    "buffers": sum(b.numel() for b in m.buffers()),
                }
            )

        deform = modules["DeformConv2d(8, 16, 3, padding=1)"]
        zeros = torch.zeros(2, 18, 16, 16)
        same_as_conv = torch.allclose(
            ops.deform_conv2d(x, zeros, deform.weight, deform.bias, padding=(1, 1)),
            nnf.conv2d(x, deform.weight, deform.bias, padding=1),
            atol=1e-5,
        )
        # A mask (modulated deformable conv, DCNv2) scales each tap; zero kills them all.
        masked = ops.deform_conv2d(
            x, zeros, deform.weight, None, padding=(1, 1), mask=torch.zeros(2, 9, 16, 16)
        )
        se = modules["SqueezeExcitation(8, 2)"]
        scale = se(torch.ones(1, 8, 4, 4))[0, :, 0, 0]
    return {
        "rows": rows,
        "deform_conv2d with zero offsets equals conv2d": bool(same_as_conv),
        "deform_conv2d with a zero mask is all zeros": bool(masked.abs().max() == 0),
        "SqueezeExcitation channel scales (sigmoid, in (0, 1))": [
            round(v, 3) for v in scale.tolist()
        ],
        "FrozenBatchNorm2d has no trainable parameters": not list(
            modules["FrozenBatchNorm2d(8)"].parameters()
        ),
        "Permute output is a view of the input": modules["Permute([0, 2, 3, 1])"](x)._base is x,
    }


@demo("DropBlock and stochastic depth")
def regularisers(p: float = 0.2, block_size: int = 5, seed: int = 0) -> dict[str, Any]:
    """What DropBlock and StochasticDepth zero out, compared with plain dropout.

    Dropout removes single pixels, which neighbouring activations easily make
    up for in a convolutional map. DropBlock removes square blocks, so whole
    regions vanish. Stochastic depth drops the entire residual branch of a
    sample ("row") or of the batch ("batch"). All three rescale what is kept,
    so the expected value is unchanged; in eval mode they do nothing.
    """
    ones = torch.ones(1, 1, 48, 48)
    with seeded(seed):
        dropout = nnf.dropout(ones, p)
        block = ops.drop_block2d(ones, p, block_size)
        # Both functions reject an even block_size. drop_block3d first shrinks the
        # block to the volume's depth, so the depth (9) is odd as well.
        block3d = ops.drop_block3d(torch.ones(1, 1, 9, 24, 24), p, block_size)
        batch = torch.ones(1000, 4)
        row = ops.stochastic_depth(batch, p, "row")
        whole = [bool(ops.stochastic_depth(batch, p, "batch").sum() == 0) for _ in range(200)]
    return {
        "dropout": dropout[0, 0],
        "drop_block2d": block[0, 0],
        "drop_block3d (first frame)": block3d[0, 0, 0],
        "kept scale": float(block.max()),
        "share zeroed: dropout, drop_block2d": (
            float((dropout == 0).float().mean()),
            float((block == 0).float().mean()),
        ),
        "stochastic_depth 'row': share of samples dropped": float((row.sum(1) == 0).float().mean()),
        "stochastic_depth 'batch': share of calls dropping all": sum(whole) / len(whole),
        "eval mode is the identity": bool(
            torch.equal(ops.drop_block2d(ones, p, block_size, training=False), ones)
            and torch.equal(ops.stochastic_depth(batch, p, "row", training=False), batch)
        ),
    }
