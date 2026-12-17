"""torchao/03 · Sparsity.

Pruning sets weights to zero. Unstructured zeros save nothing on their own: a
dense matmul multiplies by zero as fast as by anything else. The 2:4 pattern
(two zeros in every group of four) is different: recent NVIDIA GPUs have
sparse tensor cores that skip those zeros, for up to 2× faster matmuls on half
the weight memory. Which weights to drop matters too; Wanda weighs each weight
by how loud its input channel is, so a small weight on a busy input survives.

Docs: https://docs.pytorch.org/ao/stable/api_reference/api_ref_sparsity.html
      https://docs.pytorch.org/ao/stable/contributing/sparsity.html
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import torch
from torch import nn

from torch_tour import data
from torch_tour.ecosystem.torchao.t01_quantize import (
    accuracy,
    import_quietly,
    median_ms,
    single_thread,
    test_set,
    trained_classifier,
)
from torch_tour.env import Unavailable, require
from torch_tour.registry import Api, Topic, demo

sparsity = import_quietly("torchao.sparsity")

_REF = "https://docs.pytorch.org/ao/stable/api_reference/api_ref_sparsity.html"

TOPIC = Topic(
    id="torchao/03",
    title="Sparsity",
    summary=(
        "The 2:4 semi-structured pattern with apply_fake_sparsity, sparsify_ with "
        "semi_sparse_weight (its speed-up needs a CUDA GPU), activation-aware pruning with "
        "WandaSparsifier and PerChannelNormObserver, and accuracy against sparsity on a "
        "trained classifier."
    ),
    requires=("lib:torchao",),
    apis=(
        Api("torchao.sparsity.sparsify_"),
        Api("torchao.sparsity.semi_sparse_weight"),
        Api("torchao.sparsity.apply_fake_sparsity"),
        Api("torchao.sparsity.WandaSparsifier"),
        Api("torchao.sparsity.WandaSparsifier.prepare"),
        Api("torchao.sparsity.WandaSparsifier.update_mask"),
        Api("torchao.sparsity.WandaSparsifier.squash_mask"),
        Api("torchao.sparsity.PerChannelNormObserver"),
        Api("torchao.sparsity.PerChannelNormObserver.forward"),
    ),
    docs=(
        _REF,
        "https://docs.pytorch.org/ao/stable/contributing/sparsity.html",
        "https://arxiv.org/abs/2306.11695",
    ),
)


def _first_line(err: BaseException, width: int = 160) -> str:
    text = str(err).strip().splitlines()
    return f"{type(err).__name__}: {text[0][:width] if text else ''}"


@demo("The 2:4 pattern")
def two_to_four(rows: int = 8, cols: int = 32) -> dict[str, Any]:
    """Prune a layer to 2:4 with apply_fake_sparsity and check the pattern."""
    if cols % 4:
        raise ValueError("cols must be a multiple of 4")
    generator = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(cols, rows))
    with torch.no_grad():
        model[0].weight.copy_(torch.randn(rows, cols, generator=generator))
    before = model[0].weight.detach().clone()
    # "Fake" sparsity: the zeros are written into an ordinary dense weight.
    # The numerics match the sparse model, without needing sparse kernels.
    apply_fake = sparsity.apply_fake_sparsity
    apply_fake(model)
    after = model[0].weight.detach()
    groups = after.reshape(rows, cols // 4, 4)
    zeros_per_group = (groups == 0).sum(-1)
    # Within each group of four, the two largest magnitudes should survive.
    largest = before.abs().reshape(rows, cols // 4, 4).topk(2, dim=-1).indices
    kept = (groups != 0).nonzero()[:, -1].reshape(rows, cols // 4, 2).sort(-1).values
    # The real sparse format: on CPU, torch's semi-structured tensor refuses.
    try:
        holder = nn.Sequential(nn.Linear(cols, rows))
        sparsity.sparsify_(holder, sparsity.semi_sparse_weight())
        real = f"converted: {type(holder[0].weight).__name__}"
    except RuntimeError as err:
        real = _first_line(err)
    return {
        "before": before,
        "after": after,
        "mask": (after != 0).float(),
        "facts": {
            "zeros per group of 4 (all groups)": sorted(set(zeros_per_group.flatten().tolist())),
            "kept the two largest of each four": bool(torch.equal(kept, largest.sort(-1).values)),
            "fraction zero": float((after == 0).float().mean()),
            "weight type after apply_fake_sparsity": type(model[0].weight).__name__,
            "sparsify_(model, semi_sparse_weight()) here": real,
        },
    }


@demo("Wanda: weight magnitude times input activity")
def wanda_versus_magnitude(loud_channels: int = 4, loudness: float = 8.0) -> dict[str, Any]:
    """Prune half of one layer by |W| alone and by Wanda's |W| × activation norm.

    A few input channels carry much larger activations. Magnitude pruning
    ignores that; Wanda keeps the weights that read those channels, because
    removing them changes the output most.
    """
    generator = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    layer = nn.Linear(32, 16)
    x = torch.randn(256, 32, generator=generator)
    x[:, :loud_channels] *= loudness
    reference = layer(x).detach()

    # The observer on its own: it accumulates the squared L2 norm of every
    # input channel (the last dimension) over all calibration batches.
    observer = sparsity.PerChannelNormObserver()
    for batch in x.split(64):
        observer.forward(batch)
    norms = observer.norm.clone()

    weight = layer.weight.detach()
    magnitude = weight.abs()
    keep = magnitude.flatten().argsort(descending=True)[: weight.numel() // 2]
    magnitude_mask = torch.zeros(weight.numel())
    magnitude_mask[keep] = 1.0
    magnitude_mask = magnitude_mask.reshape(weight.shape)

    model = nn.Sequential(layer)
    wanda = sparsity.WandaSparsifier(sparsity_level=0.5)
    # WandaSparsifier builds on torch.ao.pruning and attaches its observer
    # through the old torch.ao.quantization prepare step, which warns that it
    # is deprecated. That is inside torchao; nothing to change here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # prepare() adds a PerChannelNormObserver to the layer and a mask
        # parametrization to its weight.
        wanda.prepare(model, [{"tensor_fqn": "0.weight"}])
        prepared = type(model[0]).__name__
        model(x)
        # step() calls update_mask for each layer: score |W| × norm, zero the
        # lowest half of the scores across the whole layer.
        wanda.step()
        wanda_mask = model[0].parametrizations.weight[0].mask.detach().float()
        # squash_mask() bakes the zeros into the weight and removes the
        # observer and the parametrization again.
        wanda.squash_mask()
    pruned = model[0].weight.detach()

    @torch.no_grad()
    def output_error(mask: torch.Tensor) -> float:
        out = nn.functional.linear(x, weight * mask, layer.bias)
        return float((out - reference).norm() / reference.norm())

    return {
        "channel norms": norms,
        "magnitude mask": magnitude_mask,
        "wanda mask": wanda_mask,
        "facts": {
            "module type after prepare": prepared,
            "module type after squash_mask": type(model[0]).__name__,
            "zeros after squash_mask": float((pruned == 0).float().mean()),
            "kept weights on loud channels, magnitude": float(
                magnitude_mask[:, :loud_channels].mean()
            ),
            "kept weights on loud channels, Wanda": float(wanda_mask[:, :loud_channels].mean()),
            "relative output error, magnitude": output_error(magnitude_mask),
            "relative output error, Wanda": output_error(wanda_mask),
        },
    }


def _magnitude_prune(model: nn.Module, level: float) -> None:
    """Zero the smallest |W| of each Linear (a per-layer baseline for Wanda)."""
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Linear):
                w = module.weight
                k = int(w.numel() * level)
                if k:
                    drop = w.abs().flatten().argsort()[:k]
                    w.view(-1)[drop] = 0.0


def _wanda_prune(model: nn.Module, calibration: torch.Tensor, **options: Any) -> None:
    names = [f"{n}.weight" for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    with warnings.catch_warnings():
        # The 2:4 option warns that it fixes the level at 50%, which is the point.
        warnings.simplefilter("ignore")
        sparsifier = sparsity.WandaSparsifier(**options)
        sparsifier.prepare(model, [{"tensor_fqn": name} for name in names])
        with torch.no_grad():
            model(calibration)
        sparsifier.step()
        sparsifier.squash_mask()


@demo("Accuracy against sparsity on the trained classifier", slow=True, fast={"levels": (0.5,)})
def accuracy_vs_sparsity(
    levels: tuple[float, ...] = (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> dict[str, Any]:
    """Prune every Linear of the classifier to several levels, without retraining.

    The result is not a ranking of methods in general. Wanda was designed for
    language models, where a few activation features are orders of magnitude
    louder than the rest (the previous demo). Here the inputs are pixels, and
    torchao's WandaSparsifier scores |W| times the squared channel norm summed
    over batches, which pushes the choice strongly towards busy pixels.
    """
    x_test, y_test = test_set()
    # Wanda needs calibration activations: a batch from the training data.
    calibration, _ = data.segment_digits(n=256, seed=0)
    curves: dict[str, list[float]] = {"magnitude": [], "Wanda": []}
    with single_thread():
        for level in levels:
            model = trained_classifier()
            _magnitude_prune(model, level)
            curves["magnitude"].append(accuracy(model, x_test, y_test))
            model = trained_classifier()
            if level > 0:
                _wanda_prune(model, calibration, sparsity_level=level)
            curves["Wanda"].append(accuracy(model, x_test, y_test))
        two_four = {}
        model = trained_classifier()
        sparsity.apply_fake_sparsity(model)
        two_four["2:4 by magnitude (apply_fake_sparsity)"] = accuracy(model, x_test, y_test)
        model = trained_classifier()
        _wanda_prune(model, calibration, semi_structured_block_size=4)
        two_four["2:4 by Wanda"] = accuracy(model, x_test, y_test)
    return {"levels": list(levels), "curves": curves, "2:4": two_four}


@demo("Semi-structured sparse kernels", slow=True, requires=("cuda",))
def semi_structured_speed(size: int = 4096, repeats: int = 20) -> dict[str, Any]:
    """Time a dense fp16 Linear against its 2:4 sparse version on a GPU.

    torch's SparseSemiStructuredTensor stores the kept half of the values plus
    small metadata, and runs on the sparse tensor cores of Ampere and newer.
    """
    require("cuda")
    if torch.cuda.get_device_capability() < (8, 0):
        raise Unavailable("2:4 sparse tensor cores need an NVIDIA GPU of compute capability 8.0+.")
    torch.manual_seed(0)
    dense = nn.Sequential(nn.Linear(size, size)).half().cuda().eval()
    sparse = nn.Sequential(nn.Linear(size, size)).half().cuda().eval()
    # Prune the dense model to 2:4 first and copy it, so both compute the same
    # function and only the storage format differs.
    sparsity.apply_fake_sparsity(dense)
    sparse.load_state_dict(dense.state_dict())
    sparsity.sparsify_(sparse, sparsity.semi_sparse_weight())
    x = torch.randn(size, size, device="cuda", dtype=torch.half)

    def timed(model: nn.Module) -> float:
        # GPU kernels run asynchronously; synchronize so the time is the kernel's.
        def run() -> None:
            model(x)
            torch.cuda.synchronize()

        return median_ms(run, repeats)

    start = time.perf_counter()
    result = {
        "dense ms": timed(dense),
        "2:4 sparse ms": timed(sparse),
        "weight type": type(sparse[0].weight).__name__,
        "max |dense - sparse|": float((dense(x) - sparse(x)).abs().max()),
    }
    result["seconds"] = time.perf_counter() - start
    return result
