"""core/20 · Convolution, pooling and vision layers.

Convolutions are how networks look at local neighbourhoods with shared weights;
pooling, padding and resampling decide what size comes out. Most bugs in vision
models are shape arithmetic or a border effect, so this topic makes both
visible: every layer is applied to a small tensor or a synthetic image and the
size formulas are checked against what the layer really returns.

Docs: https://docs.pytorch.org/docs/2.15/nn.html#convolution-layers
      https://docs.pytorch.org/docs/2.15/nn.html#pooling-layers
      https://docs.pytorch.org/docs/2.15/nn.functional.html#vision-functions
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/20",
    title="Convolution, pooling and vision layers",
    summary=(
        "Convolutions with hand-made kernels, the output-size formula checked "
        "against real layers, every padding and pooling layer on a small tensor, "
        "transposed convolution and its checkerboard artifacts, resampling with "
        "interpolate and grid_sample, and how the receptive field grows."
    ),
    apis=(
        Api("torch.nn.Conv1d"),
        Api("torch.nn.Conv2d"),
        Api("torch.nn.Conv3d"),
        Api("torch.nn.ConvTranspose1d"),
        Api("torch.nn.ConvTranspose2d"),
        Api("torch.nn.ConvTranspose3d"),
        Api("torch.nn.LazyConv1d"),
        Api("torch.nn.LazyConv2d"),
        Api("torch.nn.LazyConv3d"),
        Api("torch.nn.LazyConvTranspose1d"),
        Api("torch.nn.LazyConvTranspose2d"),
        Api("torch.nn.LazyConvTranspose3d"),
        Api("torch.nn.Unfold"),
        Api("torch.nn.Fold"),
        Api("torch.nn.MaxPool1d"),
        Api("torch.nn.MaxPool2d"),
        Api("torch.nn.MaxPool3d"),
        Api("torch.nn.MaxUnpool1d"),
        Api("torch.nn.MaxUnpool2d"),
        Api("torch.nn.MaxUnpool3d"),
        Api("torch.nn.AvgPool1d"),
        Api("torch.nn.AvgPool2d"),
        Api("torch.nn.AvgPool3d"),
        Api("torch.nn.FractionalMaxPool2d"),
        Api("torch.nn.FractionalMaxPool3d"),
        Api("torch.nn.LPPool1d"),
        Api("torch.nn.LPPool2d"),
        Api("torch.nn.LPPool3d"),
        Api("torch.nn.AdaptiveMaxPool1d"),
        Api("torch.nn.AdaptiveMaxPool2d"),
        Api("torch.nn.AdaptiveMaxPool3d"),
        Api("torch.nn.AdaptiveAvgPool1d"),
        Api("torch.nn.AdaptiveAvgPool2d"),
        Api("torch.nn.AdaptiveAvgPool3d"),
        Api("torch.nn.ReflectionPad1d"),
        Api("torch.nn.ReflectionPad2d"),
        Api("torch.nn.ReflectionPad3d"),
        Api("torch.nn.ReplicationPad1d"),
        Api("torch.nn.ReplicationPad2d"),
        Api("torch.nn.ReplicationPad3d"),
        Api("torch.nn.ZeroPad1d"),
        Api("torch.nn.ZeroPad2d"),
        Api("torch.nn.ZeroPad3d"),
        Api("torch.nn.ConstantPad1d"),
        Api("torch.nn.ConstantPad2d"),
        Api("torch.nn.ConstantPad3d"),
        Api("torch.nn.CircularPad1d"),
        Api("torch.nn.CircularPad2d"),
        Api("torch.nn.CircularPad3d"),
        Api("torch.nn.PixelShuffle"),
        Api("torch.nn.PixelUnshuffle"),
        Api("torch.nn.Upsample"),
        Api("torch.nn.UpsamplingNearest2d"),
        Api("torch.nn.UpsamplingBilinear2d"),
        Api("torch.nn.ChannelShuffle"),
        Api("torch.nn.functional.conv1d"),
        Api("torch.nn.functional.conv2d"),
        Api("torch.nn.functional.conv3d"),
        Api("torch.nn.functional.conv_transpose1d"),
        Api("torch.nn.functional.conv_transpose2d"),
        Api("torch.nn.functional.conv_transpose3d"),
        Api("torch.nn.functional.unfold"),
        Api("torch.nn.functional.fold"),
        Api("torch.nn.functional.avg_pool1d"),
        Api("torch.nn.functional.avg_pool2d"),
        Api("torch.nn.functional.avg_pool3d"),
        Api("torch.nn.functional.max_pool1d"),
        Api("torch.nn.functional.max_pool2d"),
        Api("torch.nn.functional.max_pool3d"),
        Api("torch.nn.functional.max_unpool1d"),
        Api("torch.nn.functional.max_unpool2d"),
        Api("torch.nn.functional.max_unpool3d"),
        Api("torch.nn.functional.lp_pool1d"),
        Api("torch.nn.functional.lp_pool2d"),
        Api("torch.nn.functional.lp_pool3d"),
        Api("torch.nn.functional.adaptive_max_pool1d"),
        Api("torch.nn.functional.adaptive_max_pool2d"),
        Api("torch.nn.functional.adaptive_max_pool3d"),
        Api("torch.nn.functional.adaptive_avg_pool1d"),
        Api("torch.nn.functional.adaptive_avg_pool2d"),
        Api("torch.nn.functional.adaptive_avg_pool3d"),
        Api("torch.nn.functional.fractional_max_pool2d"),
        Api("torch.nn.functional.fractional_max_pool3d"),
        Api("torch.nn.functional.pixel_shuffle"),
        Api("torch.nn.functional.pixel_unshuffle"),
        Api("torch.nn.functional.pad"),
        Api("torch.nn.functional.interpolate"),
        Api("torch.nn.functional.grid_sample"),
        Api("torch.nn.functional.affine_grid"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/nn.html#convolution-layers",
        "https://docs.pytorch.org/docs/2.15/nn.html#pooling-layers",
        "https://docs.pytorch.org/docs/2.15/nn.html#padding-layers",
        "https://docs.pytorch.org/docs/2.15/nn.html#vision-layers",
        "https://docs.pytorch.org/docs/2.15/nn.functional.html",
    ),
)


def test_image(size: int = 48) -> torch.Tensor:
    """A synthetic grayscale image (size, size) with edges in every direction.

    A bright square, a disc, a diagonal line and a smooth ramp: enough structure
    to tell an edge detector from a blur at a glance, with no dataset needed.
    """
    ys, xs = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    img = 0.25 * xs / (size - 1)
    q = size // 8
    img[q : 3 * q, q : 3 * q] = 1.0
    disc = (ys - 5.5 * q) ** 2 + (xs - 5.5 * q) ** 2 <= (1.6 * q) ** 2
    img[disc] = 0.8
    line = (ys - (size - 1 - xs)).abs() <= 0
    img[line] = 1.0
    return img.float()


KERNELS: dict[str, list[list[float]]] = {
    "identity": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
    "box blur": [[1 / 9] * 3] * 3,
    "gaussian blur": [[1 / 16, 2 / 16, 1 / 16], [2 / 16, 4 / 16, 2 / 16], [1 / 16, 2 / 16, 1 / 16]],
    "sharpen": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
    "sobel x (vertical edges)": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    "sobel y (horizontal edges)": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
    "laplacian (all edges)": [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
    "emboss": [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]],
}


@demo("Hand-made kernels on an image")
def hand_made_kernels(size: int = 48, padding_mode: str = "replicate") -> dict[str, Any]:
    """Apply classic 3x3 filters with `F.conv2d`: what a convolution computes.

    A trained CNN learns kernels like these in its first layer. Writing them by
    hand shows that a convolution is nothing more than a weighted sum over a
    sliding window, with the same weights at every position.
    """
    img = test_image(size)
    x = img.view(1, 1, size, size)
    names = list(KERNELS)
    # conv2d wants weights shaped (out_channels, in_channels, kH, kW). Stacking
    # the kernels as 8 output channels applies all of them in one call.
    weight = torch.tensor([KERNELS[n] for n in names]).unsqueeze(1)
    # Pad by hand so the border mode is a choice. conv2d(padding=1) would pad
    # with zeros, which every edge filter then reports as an edge at the border.
    mode = "constant" if padding_mode == "zeros" else padding_mode
    padded = F.pad(x, (1, 1, 1, 1), mode=mode)
    out = F.conv2d(padded, weight)

    # The same computation through the layer class, to show the two are one thing.
    layer = nn.Conv2d(1, len(names), kernel_size=3, bias=False)
    with torch.no_grad():
        layer.weight.copy_(weight)
    return {
        "image": img,
        "kernels": {n: weight[i, 0] for i, n in enumerate(names)},
        "filtered": {n: out[0, i] for i, n in enumerate(names)},
        "output shape": tuple(out.shape),
        "nn.Conv2d with the same weights gives the same result": bool(
            torch.allclose(layer(padded), out)
        ),
    }


def _conv_out(size: int, kernel: int, stride: int, padding: int, dilation: int) -> int:
    # The formula from the Conv docs. The floor is what silently drops the last
    # rows or columns when the stride does not divide evenly.
    return (size + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


def _transposed_out(
    size: int, kernel: int, stride: int, padding: int, dilation: int, output_padding: int = 0
) -> int:
    return (size - 1) * stride - 2 * padding + dilation * (kernel - 1) + output_padding + 1


@demo("Output-size explorer: kernel, stride, padding, dilation, groups")
def conv_output_size(
    size: int = 12,
    kernel: int = 3,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
    channels: int = 4,
    transposed: bool = False,
) -> dict[str, Any]:
    """Compare the documented size formula with what the layer really returns.

    The coverage matrix shows which input positions feed each output position
    (found by pushing one-hot signals through a 1-D layer with all-one weights).
    It makes stride, dilation and the dropped border visible.
    """
    span = dilation * (kernel - 1) + 1
    if not transposed and span > size + 2 * padding:
        # Not a crash: the answer the layer itself would give, in plain words.
        return {"error": f"kernel span {span} is larger than the padded input {size + 2 * padding}"}
    if channels % groups:
        return {"error": f"groups={groups} must divide the channel count {channels}"}
    if transposed and padding > span - 1:
        return {"error": "padding removes more than the kernel adds: output would be empty"}

    make_out = _transposed_out if transposed else _conv_out
    predicted = make_out(size, kernel, stride, padding, dilation)
    classes = (
        (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)
        if transposed
        else (nn.Conv1d, nn.Conv2d, nn.Conv3d)
    )
    actual = {}
    for dims, cls in enumerate(classes, start=1):
        layer = cls(channels, channels, kernel, stride, padding, dilation=dilation, groups=groups)
        # The formula applies to every spatial dimension independently, so the
        # same numbers must come out for 1-D, 2-D and 3-D layers.
        x = torch.zeros(1, channels, *([size] * dims))
        actual[cls.__name__] = tuple(layer(x).shape[2:])

    # One-hot inputs: row i of the result tells which outputs input i reaches.
    ones = torch.ones(1, 1, kernel)
    eye = torch.eye(size).unsqueeze(1)
    if transposed:
        reach = F.conv_transpose1d(eye, ones, stride=stride, padding=padding, dilation=dilation)
    else:
        reach = F.conv1d(eye, ones, stride=stride, padding=padding, dilation=dilation)
    coverage = reach[:, 0].T  # (output position, input position)

    layer2d = classes[1](channels, channels, kernel, groups=groups)
    return {
        "formula": (
            "(in - 1)*stride - 2*padding + dilation*(kernel - 1) + output_padding + 1"
            if transposed
            else "floor((in + 2*padding - dilation*(kernel - 1) - 1) / stride) + 1"
        ),
        "predicted size per dimension": predicted,
        "actual": actual,
        "formula matches": all(set(shape) == {predicted} for shape in actual.values()),
        "kernel span with dilation": span,
        # Input positions that no output looks at (only possible when stride > 1
        # or the stride does not divide evenly).
        "input positions never used": int((coverage.sum(0) == 0).sum()),
        # Each group has its own filters that see only channels/groups inputs,
        # so the weight count drops by the factor `groups`.
        "weight shape (2d)": tuple(layer2d.weight.shape),
        "parameters (2d, with bias)": sum(p.numel() for p in layer2d.parameters()),
        "coverage": coverage,
    }


@demo("Convolution classes, lazy variants and functional forms")
def conv_family(size: int = 8, channels: int = 3) -> list[dict[str, Any]]:
    """Every convolution layer once, checked against its `nn.functional` twin.

    The classes own the weights; the functions take them as arguments. The lazy
    variants infer `in_channels` from the first input (see core/19).
    """
    torch.manual_seed(0)
    family = [
        (1, nn.Conv1d, nn.LazyConv1d, F.conv1d),
        (1, nn.ConvTranspose1d, nn.LazyConvTranspose1d, F.conv_transpose1d),
        (2, nn.Conv2d, nn.LazyConv2d, F.conv2d),
        (2, nn.ConvTranspose2d, nn.LazyConvTranspose2d, F.conv_transpose2d),
        (3, nn.Conv3d, nn.LazyConv3d, F.conv3d),
        (3, nn.ConvTranspose3d, nn.LazyConvTranspose3d, F.conv_transpose3d),
    ]
    rows = []
    for dims, cls, lazy_cls, fn in family:
        x = torch.randn(2, channels, *([size] * dims))
        layer = cls(channels, 4, kernel_size=3, stride=2, padding=1)
        lazy = lazy_cls(4, kernel_size=3, stride=2, padding=1)
        lazy(x)
        y = layer(x)
        rows.append(
            {
                "layer": cls.__name__,
                "input": tuple(x.shape),
                "output": tuple(y.shape),
                # Transposed layers store (in, out, ...): the two channel axes
                # are swapped relative to a normal convolution.
                "weight": tuple(layer.weight.shape),
                "lazy class": lazy_cls.__name__,
                "lazy layer became": type(lazy).__name__,
                "functional form": f"F.{fn.__name__}",
                "functional == module": bool(
                    torch.allclose(
                        fn(x, layer.weight, layer.bias, stride=2, padding=1), y, atol=1e-6
                    )
                ),
            }
        )
    return rows


@demo("Unfold and Fold: convolution as patches times a matrix")
def unfold_fold(size: int = 6, kernel: int = 3, stride: int = 1) -> dict[str, Any]:
    """`Unfold` cuts out sliding patches; `Fold` puts patches back by summing overlaps.

    A convolution is unfold + one matrix product, which is how custom
    patch-based operations (local attention, non-local means) are written.
    """
    g = torch.Generator().manual_seed(0)
    x = torch.arange(float(size * size)).view(1, 1, size, size)
    weight = torch.randn(2, 1, kernel, kernel, generator=g)

    patches = F.unfold(x, kernel_size=kernel, stride=stride)
    # Each column is one flattened patch: (N, C*k*k, number_of_patches).
    side = (size - kernel) // stride + 1
    by_matmul = (weight.view(2, -1) @ patches).view(1, 2, side, side)
    by_conv = F.conv2d(x, weight, stride=stride)

    # Fold is not the inverse of Unfold: overlapping positions are added up.
    # Folding all-one patches counts how often each pixel was covered, and
    # dividing by that count gives the true inverse.
    fold = nn.Fold(output_size=(size, size), kernel_size=kernel, stride=stride)
    refolded = fold(patches)
    counts = fold(torch.ones_like(patches))
    covered = counts > 0
    recovered = torch.where(covered, refolded / counts.clamp(min=1), x)
    return {
        "input": x[0, 0],
        "unfold output shape (N, C*k*k, L)": tuple(patches.shape),
        "first patch": patches[0, :, 0].view(kernel, kernel),
        "conv2d == weight @ unfold(x)": bool(torch.allclose(by_matmul, by_conv, atol=1e-4)),
        "nn.Unfold == F.unfold": bool(
            torch.equal(nn.Unfold(kernel_size=kernel, stride=stride)(x), patches)
        ),
        "nn.Fold == F.fold": bool(
            torch.equal(refolded, F.fold(patches, (size, size), kernel_size=kernel, stride=stride))
        ),
        "fold(unfold(x)) == x": bool(torch.equal(refolded, x)),
        "overlap count": counts[0, 0],
        # With stride > 1 some border pixels may belong to no patch at all;
        # those cannot be recovered and are left out of the comparison.
        "pixels in no patch": int((~covered).sum()),
        "fold(unfold(x)) / count == x (on covered pixels)": bool(torch.allclose(recovered, x)),
    }


@demo("Padding layers and modes")
def padding_gallery(pad: int = 2, value: float = 9.0) -> dict[str, Any]:
    """Every padding layer on a small tensor, in 1-D and 2-D, plus the 3-D shapes.

    The border rule changes what a convolution sees at the edge: zeros create an
    artificial edge, reflection and replication continue the image, circular
    padding is right for periodic data such as angles or wrapped maps.
    """
    line = torch.arange(1.0, 6.0).view(1, 1, 5)
    grid = torch.arange(1.0, 10.0).view(1, 1, 3, 3)
    cube = torch.arange(27.0).view(1, 1, 3, 3, 3)
    # Reflection needs pad < size (it mirrors without repeating the edge value),
    # circular needs pad <= size. Clamp instead of failing on a large slider value.
    p1, p2 = min(pad, 4), min(pad, 2)
    families = {
        "Zero": (nn.ZeroPad1d(p1), nn.ZeroPad2d(p2), nn.ZeroPad3d(p2)),
        "Constant": (
            nn.ConstantPad1d(p1, value),
            nn.ConstantPad2d(p2, value),
            nn.ConstantPad3d(p2, value),
        ),
        "Reflection": (nn.ReflectionPad1d(p1), nn.ReflectionPad2d(p2), nn.ReflectionPad3d(p2)),
        "Replication": (nn.ReplicationPad1d(p1), nn.ReplicationPad2d(p2), nn.ReplicationPad3d(p2)),
        "Circular": (nn.CircularPad1d(p1), nn.CircularPad2d(p2), nn.CircularPad3d(p2)),
    }
    one_d, two_d, shapes = {}, {}, []
    for family, (l1, l2, l3) in families.items():
        one_d[f"{family}Pad1d({p1})"] = l1(line)[0]
        two_d[f"{family}Pad2d({p2})"] = l2(grid)[0, 0]
        shapes.append(
            {
                "family": family,
                "1d: (1,1,5) ->": tuple(l1(line).shape),
                "2d: (1,1,3,3) ->": tuple(l2(grid).shape),
                "3d: (1,1,3,3,3) ->": tuple(l3(cube).shape),
            }
        )

    # F.pad is the general tool: one (left, right) pair per dimension, starting
    # from the LAST dimension, and the pairs may differ.
    asym = F.pad(grid, (2, 0, 0, 1), mode="constant", value=0.0)
    # Negative padding crops.
    cropped = F.pad(grid, (-1, -1, 0, 0))
    modes = {
        mode: bool(
            torch.equal(F.pad(grid, (p2,) * 4, mode=mode), two_d[f"{layer}Pad2d({p2})"][None, None])
        )
        for mode, layer in (
            ("reflect", "Reflection"),
            ("replicate", "Replication"),
            ("circular", "Circular"),
        )
    }
    # Convolutions can pad by themselves; padding_mode picks the same rules.
    conv_modes = {}
    for mode in ("zeros", "reflect", "replicate", "circular"):
        conv = nn.Conv1d(1, 1, 3, padding=1, padding_mode=mode, bias=False)
        with torch.no_grad():
            conv.weight.copy_(torch.tensor([[[1.0, 0.0, 0.0]]]))  # copies the left neighbour
        conv_modes[mode] = conv(line).flatten().tolist()
    return {
        "1d": one_d,
        "2d": two_d,
        "shapes": shapes,
        "F.pad(x, (2, 0, 0, 1)): left 2, bottom 1": asym[0, 0],
        "F.pad(x, (-1, -1, 0, 0)) crops to": tuple(cropped.shape),
        "F.pad mode equals the layer": modes,
        "Conv1d padding_mode: value seen left of each position": conv_modes,
    }


@demo("Pooling layers on a small tensor")
def pooling_gallery(
    kernel: int = 2, stride: int = 2, norm_type: float = 2.0, seed: int = 0
) -> dict[str, Any]:
    """All 2-D pooling layers on one 6x6 input, and the 1-D / 3-D / functional forms.

    Pooling shrinks the map and adds tolerance to small shifts. Adaptive pooling
    is defined by the output size instead of the window, which is how a network
    accepts images of any size before its final linear layer.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 10, (1, 1, 6, 6), generator=g).float()
    # FractionalMaxPool draws its window positions at random. Passing the
    # samples in makes the demo reproducible without seeding the global RNG.
    samples = torch.rand(1, 1, 2, generator=g)
    two_d = {
        "input": x[0, 0],
        f"MaxPool2d({kernel}, {stride})": nn.MaxPool2d(kernel, stride)(x)[0, 0],
        f"AvgPool2d({kernel}, {stride})": nn.AvgPool2d(kernel, stride)(x)[0, 0],
        # LPPool is (sum of x^p)^(1/p): p=1 is a sum, large p approaches max.
        f"LPPool2d(p={norm_type:g}, {kernel}, {stride})": nn.LPPool2d(norm_type, kernel, stride)(x)[
            0, 0
        ],
        "AdaptiveMaxPool2d(3)": nn.AdaptiveMaxPool2d(3)(x)[0, 0],
        "AdaptiveAvgPool2d(3)": nn.AdaptiveAvgPool2d(3)(x)[0, 0],
        # Global average pooling: the usual bridge from feature maps to a classifier.
        "AdaptiveAvgPool2d(1)": nn.AdaptiveAvgPool2d(1)(x)[0, 0],
        "FractionalMaxPool2d(2, output_size=4)": nn.FractionalMaxPool2d(
            2, output_size=4, _random_samples=samples
        )(x)[0, 0],
    }

    # Options that change the border handling.
    odd = torch.arange(25.0).view(1, 1, 5, 5)
    options = {
        "MaxPool2d(2) on 5x5 (floor)": tuple(nn.MaxPool2d(2)(odd).shape[2:]),
        # ceil_mode keeps the partial window at the border instead of dropping it.
        "MaxPool2d(2, ceil_mode=True) on 5x5": tuple(
            nn.MaxPool2d(2, ceil_mode=True)(odd).shape[2:]
        ),
        # With padding, the zeros are averaged in unless count_include_pad=False.
        "AvgPool2d(3, 1, padding=1) corner": float(
            nn.AvgPool2d(3, 1, padding=1)(odd + 1)[0, 0, 0, 0]
        ),
        "AvgPool2d(..., count_include_pad=False) corner": float(
            nn.AvgPool2d(3, 1, padding=1, count_include_pad=False)(odd + 1)[0, 0, 0, 0]
        ),
        "MaxPool2d(2, stride=1, dilation=2) on 5x5": tuple(
            nn.MaxPool2d(2, stride=1, dilation=2)(odd).shape[2:]
        ),
    }

    # (dims, layer class, functional form, arguments shared by both)
    pairs = [
        (1, nn.MaxPool1d, F.max_pool1d, (2,)),
        (1, nn.AvgPool1d, F.avg_pool1d, (2,)),
        (1, nn.LPPool1d, F.lp_pool1d, (2.0, 2)),
        (1, nn.AdaptiveMaxPool1d, F.adaptive_max_pool1d, (3,)),
        (1, nn.AdaptiveAvgPool1d, F.adaptive_avg_pool1d, (3,)),
        (2, nn.MaxPool2d, F.max_pool2d, (2,)),
        (2, nn.AvgPool2d, F.avg_pool2d, (2,)),
        (2, nn.LPPool2d, F.lp_pool2d, (2.0, 2)),
        (2, nn.AdaptiveMaxPool2d, F.adaptive_max_pool2d, (3,)),
        (2, nn.AdaptiveAvgPool2d, F.adaptive_avg_pool2d, (3,)),
        (3, nn.MaxPool3d, F.max_pool3d, (2,)),
        (3, nn.AvgPool3d, F.avg_pool3d, (2,)),
        (3, nn.LPPool3d, F.lp_pool3d, (2.0, 2)),
        (3, nn.AdaptiveMaxPool3d, F.adaptive_max_pool3d, (3,)),
        (3, nn.AdaptiveAvgPool3d, F.adaptive_avg_pool3d, (3,)),
    ]
    family = []
    inputs = {dims: torch.rand(1, 2, *([8] * dims), generator=g) for dims in (1, 2, 3)}
    for dims, cls, fn, args in pairs:
        t = inputs[dims]
        y = cls(*args)(t)
        family.append(
            {
                "layer": cls.__name__,
                "input": tuple(t.shape),
                "output": tuple(y.shape),
                "functional": f"F.{fn.__name__}",
                "functional == module": bool(torch.equal(fn(t, *args), y)),
            }
        )
    # Fractional pooling exists for 2-D and 3-D only.
    fractional = [
        (2, nn.FractionalMaxPool2d, F.fractional_max_pool2d),
        (3, nn.FractionalMaxPool3d, F.fractional_max_pool3d),
    ]
    for dims, cls, fn in fractional:
        t = inputs[dims]
        rs = torch.rand(1, 2, dims, generator=g)
        y = cls(2, output_size=5, _random_samples=rs)(t)
        family.append(
            {
                "layer": cls.__name__,
                "input": tuple(t.shape),
                "output": tuple(y.shape),
                "functional": f"F.{fn.__name__}",
                "functional == module": bool(
                    torch.equal(fn(t, 2, output_size=5, _random_samples=rs), y)
                ),
            }
        )
    return {"2d": two_d, "options": options, "family": family}


@demo("MaxUnpool: put the maxima back where they came from")
def max_unpool(seed: int = 0) -> dict[str, Any]:
    """`MaxPool(return_indices=True)` remembers the winners; `MaxUnpool` restores them.

    Everything that was not a maximum comes back as zero, so this is a partial
    inverse. Encoder-decoder segmentation networks (SegNet) use it to upsample
    while keeping the exact positions of the features.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(1, 10, (1, 1, 4, 4), generator=g).float()
    pool = nn.MaxPool2d(2, return_indices=True)
    pooled, indices = pool(x)
    restored = nn.MaxUnpool2d(2)(pooled, indices)

    family = {}
    trios = [
        (F.max_pool1d, nn.MaxUnpool1d, F.max_unpool1d),
        (F.max_pool2d, nn.MaxUnpool2d, F.max_unpool2d),
        (F.max_pool3d, nn.MaxUnpool3d, F.max_unpool3d),
    ]
    for dims, (pool_fn, unpool_cls, unpool_fn) in enumerate(trios, start=1):
        t = torch.rand(1, 1, *([4] * dims), generator=g)
        p, idx = pool_fn(t, 2, return_indices=True)
        by_layer = unpool_cls(2)(p, idx)
        by_fn = unpool_fn(p, idx, 2)
        family[f"MaxUnpool{dims}d: shape back, layer == functional"] = (
            tuple(by_layer.shape),
            bool(torch.equal(by_layer, by_fn)),
        )
    # A 5-wide input pools to 2 and would unpool to 4: the size is ambiguous,
    # so output_size says which of the possible inputs is meant.
    odd = torch.rand(1, 1, 5, generator=g)
    p, idx = F.max_pool1d(odd, 2, return_indices=True)
    return {
        "input": x[0, 0],
        "pooled": pooled[0, 0],
        # Indices are positions in the flattened H*W plane of each channel.
        "indices (flat positions)": indices[0, 0],
        "unpooled": restored[0, 0],
        "non-zero values kept": int((restored != 0).sum()),
        "family": family,
        "unpool of a 5-wide input without output_size": tuple(F.max_unpool1d(p, idx, 2).shape),
        "with output_size=[5]": tuple(F.max_unpool1d(p, idx, 2, output_size=[5]).shape),
    }


@demo("Transposed convolution and checkerboard artifacts")
def transposed_checkerboard(kernel: int = 3, stride: int = 2, size: int = 6) -> dict[str, Any]:
    """Why upsampling with ConvTranspose2d can print a grid onto the output.

    A transposed convolution stamps the kernel once per input pixel, `stride`
    apart. When the kernel size is not a multiple of the stride, the stamps
    overlap unevenly: some output pixels receive more contributions than their
    neighbours. With a constant input and constant weights that unevenness is
    the whole output. Resize-then-convolve has no such pattern.
    """
    x = torch.ones(1, 1, size, size)
    up = nn.ConvTranspose2d(1, 1, kernel, stride=stride, bias=False)
    nn.init.ones_(up.weight)
    stamped = up(x)[0, 0].detach()
    # The outermost kernel-1 pixels always get fewer stamps (there is nothing
    # beyond the border to overlap with), so uniformity is judged on the interior.
    edge = kernel - 1
    inner = stamped[edge : stamped.shape[0] - edge, edge : stamped.shape[1] - edge]
    # The alternative: nearest-neighbour upsampling, then an ordinary convolution.
    # Zero padding is added by hand (left and right may differ for even kernels)
    # so that the output keeps the upsampled size.
    conv = nn.Conv2d(1, 1, kernel, bias=False)
    nn.init.ones_(conv.weight)
    before, after = (kernel - 1) // 2, kernel // 2
    upsampled = F.interpolate(x, scale_factor=stride, mode="nearest")
    resized = conv(F.pad(upsampled, (before, after, before, after)))[0, 0].detach()
    inner_resized = resized[after : resized.shape[0] - after, after : resized.shape[1] - after]
    return {
        "ConvTranspose2d: contributions per output pixel": stamped,
        "upsample + Conv2d": resized,
        "transposed output size": tuple(stamped.shape),
        "kernel divisible by stride": kernel % stride == 0,
        "interior is uniform (transposed)": bool(inner.min() == inner.max()),
        "interior min / max (transposed)": (float(inner.min()), float(inner.max())),
        "interior is uniform (upsample + conv)": bool(inner_resized.min() == inner_resized.max()),
        # Several input sizes of a strided convolution map to the same output
        # size. output_padding (always smaller than the stride) says which one
        # to invert by adding rows on one side.
        "with output_padding=stride-1": tuple(
            nn.ConvTranspose2d(1, 1, kernel, stride=stride, output_padding=stride - 1)(x).shape[2:]
        ),
    }


@demo("PixelShuffle, Upsample and ChannelShuffle")
def vision_layers(factor: int = 2) -> dict[str, Any]:
    """The layers that rearrange or resample without learnable weights."""
    c = factor * factor
    # Channel k is filled with the value k, so the rearrangement is readable.
    x = torch.arange(float(c)).view(1, c, 1, 1).expand(1, c, 2, 2).contiguous()
    shuffled = nn.PixelShuffle(factor)(x)
    back = nn.PixelUnshuffle(factor)(shuffled)

    small = torch.tensor([[0.0, 1.0], [2.0, 3.0]]).view(1, 1, 2, 2)
    nearest = nn.UpsamplingNearest2d(scale_factor=factor)(small)
    bilinear = nn.UpsamplingBilinear2d(scale_factor=factor)(small)

    # Six channels in two groups of three: ChannelShuffle interleaves the groups,
    # which lets information cross between grouped convolutions (ShuffleNet).
    channels = torch.arange(6.0).view(1, 6, 1, 1)
    return {
        "input shape": tuple(x.shape),
        # (N, C*r*r, H, W) -> (N, C, H*r, W*r): depth becomes resolution.
        "PixelShuffle output shape": tuple(shuffled.shape),
        "PixelShuffle output (channel ids as values)": shuffled[0, 0],
        "PixelUnshuffle restores the input": bool(torch.equal(back, x)),
        "F.pixel_shuffle == layer": bool(torch.equal(F.pixel_shuffle(x, factor), shuffled)),
        "F.pixel_unshuffle == layer": bool(torch.equal(F.pixel_unshuffle(shuffled, factor), back)),
        "2x2 input": small[0, 0],
        "UpsamplingNearest2d": nearest[0, 0],
        "UpsamplingBilinear2d": bilinear[0, 0],
        # The two Upsampling*2d classes are thin wrappers that the docs call
        # deprecated in favor of interpolate; nn.Upsample is the general layer.
        "UpsamplingNearest2d == Upsample(mode='nearest')": bool(
            torch.equal(nearest, nn.Upsample(scale_factor=factor, mode="nearest")(small))
        ),
        # The wrapper fixes align_corners=True, which is NOT the default of
        # Upsample / interpolate: the corners keep their exact values.
        "UpsamplingBilinear2d == Upsample('bilinear', align_corners=True)": bool(
            torch.equal(
                bilinear,
                nn.Upsample(scale_factor=factor, mode="bilinear", align_corners=True)(small),
            )
        ),
        "... == Upsample('bilinear') with the default align_corners": bool(
            torch.equal(bilinear, nn.Upsample(scale_factor=factor, mode="bilinear")(small))
        ),
        "ChannelShuffle(2) on channels 0..5": nn.ChannelShuffle(2)(channels).flatten().tolist(),
    }


@demo("interpolate: modes, align_corners and antialias")
def interpolate_modes(
    scale: float = 3.0, align_corners: bool = False, antialias: bool = False, size: int = 24
) -> dict[str, Any]:
    """Resize one image with every mode, up or down.

    Downscaling without `antialias` samples a few source pixels and skips the
    rest, so fine patterns turn into moire. `antialias=True` (bilinear and
    bicubic only) averages over the whole footprint first.
    """
    img = test_image(size)
    # Thin stripes (one bright column in every three, mean 1/3): the classic
    # input on which naive downsampling fails.
    img[:, size // 2 :] = (torch.arange(size - size // 2) % 3 == 0).float()
    x = img.view(1, 1, size, size)
    out: dict[str, torch.Tensor] = {"input": img}
    for mode in ("nearest", "nearest-exact", "area", "bilinear", "bicubic"):
        kwargs: dict[str, Any] = {}
        if mode in ("bilinear", "bicubic"):
            # Only the interpolating modes accept these two options.
            kwargs = {"align_corners": align_corners, "antialias": antialias}
        out[mode] = F.interpolate(x, scale_factor=scale, mode=mode, **kwargs)[0, 0]

    ramp = torch.tensor([[[0.0, 10.0]]])
    volume = torch.rand(1, 1, 2, 2, 2, generator=torch.Generator().manual_seed(0))
    facts = {
        "output size": tuple(out["bilinear"].shape),
        # Bicubic overshoots: values can leave the input range. Clamp images after it.
        "bicubic range": (float(out["bicubic"].min()), float(out["bicubic"].max())),
        "bilinear range": (float(out["bilinear"].min()), float(out["bilinear"].max())),
        # align_corners=True maps the first and last samples exactly onto the
        # ends. False (the default) treats samples as pixel centres, so the new
        # samples near the border sit outside the old centres and repeat the edge value.
        "linear [0, 10] -> 5, align_corners=False": F.interpolate(
            ramp, size=5, mode="linear", align_corners=False
        )
        .flatten()
        .tolist(),
        "linear [0, 10] -> 5, align_corners=True": F.interpolate(
            ramp, size=5, mode="linear", align_corners=True
        )
        .flatten()
        .tolist(),
        "trilinear (1,1,2,2,2) x2 ->": tuple(
            F.interpolate(volume, scale_factor=2, mode="trilinear").shape
        ),
        "size= instead of scale_factor=": tuple(F.interpolate(x, size=(5, 7)).shape),
    }
    return {"images": out, "facts": facts}


@demo("A spatial transform with affine_grid and grid_sample")
def spatial_transform(
    angle: float = 30.0,
    zoom: float = 1.0,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    size: int = 48,
) -> dict[str, Any]:
    """Rotate, zoom and shift an image by resampling it on a transformed grid.

    `affine_grid` turns a 2x3 matrix into, for every OUTPUT pixel, the input
    coordinate to read from (in [-1, 1] units); `grid_sample` does the reading.
    Because the matrix maps output to input, it is the inverse of the motion you
    see. Everything is differentiable, which is what a spatial transformer
    network trains through.
    """
    img = test_image(size).view(1, 1, size, size)
    a = math.radians(angle)
    # Output -> input mapping: dividing by `zoom` makes the content look larger.
    theta = torch.tensor(
        [
            [math.cos(a) / zoom, -math.sin(a) / zoom, shift_x],
            [math.sin(a) / zoom, math.cos(a) / zoom, shift_y],
        ]
    ).unsqueeze(0)
    grid = F.affine_grid(theta, list(img.shape), align_corners=False)
    warped = F.grid_sample(img, grid, mode=mode, padding_mode=padding_mode, align_corners=False)

    identity = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    same = F.grid_sample(
        img, F.affine_grid(identity, list(img.shape), align_corners=False), align_corners=False
    )
    theta_grad = theta.clone().requires_grad_()
    F.grid_sample(
        img, F.affine_grid(theta_grad, list(img.shape), align_corners=False), align_corners=False
    ).sum().backward()
    return {
        "input": img[0, 0],
        "warped": warped[0, 0],
        "theta": theta[0],
        # (N, H_out, W_out, 2): an (x, y) pair per output pixel, x first.
        "grid shape": tuple(grid.shape),
        "grid corner (top-left) reads input (x, y)": grid[0, 0, 0].tolist(),
        "identity theta reproduces the image": bool(torch.allclose(same, img, atol=1e-5)),
        "gradient reaches theta": bool(theta_grad.grad.abs().sum() > 0),
    }


@demo("Receptive field growth through stacked layers")
def receptive_field(
    layers: int = 4, kernel: int = 3, stride: int = 1, dilation: int = 1, size: int = 65
) -> dict[str, Any]:
    """How much of the input one output unit can see, measured with autograd.

    The gradient of a single output unit with respect to the input is non-zero
    exactly inside its receptive field. Its magnitude is far from uniform: the
    centre is counted on many more paths than the rim, so the *effective*
    receptive field is much smaller than the theoretical one.
    """
    convs = []
    for _ in range(layers):
        conv = nn.Conv2d(1, 1, kernel, stride=stride, dilation=dilation, bias=False)
        # All-one weights: the gradient then counts paths from input to output.
        nn.init.ones_(conv.weight)
        convs.append(conv)
    net = nn.Sequential(*convs)

    # The closed form: each layer adds (k-1)*dilation steps, measured in input
    # pixels, i.e. multiplied by the product of all earlier strides.
    field, jump, growth = 1, 1, []
    for _ in range(layers):
        field += (kernel - 1) * dilation * jump
        jump *= stride
        growth.append(field)

    if field > size:
        # The measurement needs the whole field to fit inside the input.
        return {
            "receptive field after each layer (formula)": growth,
            "error": f"the field ({field} px) is larger than the {size} px input",
        }
    x = torch.zeros(1, 1, size, size, requires_grad=True)
    out = net(x)
    centre = out[0, 0, out.shape[2] // 2, out.shape[3] // 2]
    (grad,) = torch.autograd.grad(centre, x)
    touched = grad[0, 0] > 0
    # Extent from the first to the last touched row. With stride > kernel there
    # are untouched rows in between: the field has holes, its extent does not change.
    hit = touched.any(dim=1).nonzero().flatten()
    rows = int(hit[-1] - hit[0]) + 1
    weights = grad[0, 0] / grad.max()
    return {
        "receptive field after each layer (formula)": growth,
        "theoretical size": field,
        "measured extent (non-zero gradient)": rows,
        "formula matches measurement": rows == field,
        # Share of the field whose weight is at least half of the centre's.
        "pixels with at least half the peak weight": int((weights >= 0.5).sum()),
        "pixels in the field": int(touched.sum()),
        "output size": tuple(out.shape[2:]),
        "influence": weights,
    }
