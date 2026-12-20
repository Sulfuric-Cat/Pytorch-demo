"""opacus/02 · Per-sample gradients.

Plain backpropagation sums the gradients of a batch into one tensor per
parameter. DP-SGD needs each example's own gradient, because it clips each
one before summing. Opacus computes them in one backward pass: module hooks
with a hand-written rule per layer type, torch.func as a fallback, or
expanded weights. This topic checks them against torch.func's vmap(grad)
and a plain loop, then walks through one DPOptimizer step (clip, sum, add
noise, scale) and the per-layer and adaptive clipping variants.

Docs: https://opacus.ai/api/grad_sample_module.html
      https://opacus.ai/api/optim/dp_optimizer.html
      https://opacus.ai/api/optim/dp_per_layer_optimizer.html
      https://opacus.ai/api/utils/tensor_utils.html
"""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import nn
from torch.func import functional_call, grad, vmap

from torch_tour import data
from torch_tour.ecosystem.opacus.t01_privacy_engine import doc, mlp, moon_splits, one_thread, quiet
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

opacus = optional_import("opacus")
grad_sample = optional_import("opacus.grad_sample")
optimizers = optional_import("opacus.optimizers")
tensor_utils = optional_import("opacus.utils.tensor_utils")
module_utils = optional_import("opacus.utils.module_utils")

_GSM = "opacus.grad_sample.grad_sample_module.GradSampleModule"
_OPT = "opacus.optimizers.optimizer.DPOptimizer"

TOPIC = Topic(
    id="opacus/02",
    title="Per-sample gradients",
    summary=(
        "GradSampleModule in its three modes (hooks, functorch, expanded weights) checked "
        "against torch.func and a loop; one DPOptimizer step taken apart into clipping, "
        "summing, noise and scaling; DPPerLayerOptimizer and AdaClipDPOptimizer; and how a "
        "convolution's per-sample gradient is computed with the tensor utilities."
    ),
    requires=("lib:opacus",),
    apis=(
        Api("opacus.GradSampleModule", url=doc("grad_sample_module.html", _GSM)),
        Api(
            "opacus.grad_sample.GradSampleModuleExpandedWeights", url=doc("grad_sample_module.html")
        ),
        Api("opacus.grad_sample.get_gsm_class", url=doc("grad_sample_module.html")),
        Api("opacus.optimizers.DPOptimizer", url=doc("optim/dp_optimizer.html", _OPT)),
        Api(
            "opacus.optimizers.DPOptimizer.clip_and_accumulate",
            url=doc("optim/dp_optimizer.html", f"{_OPT}.clip_and_accumulate"),
        ),
        Api(
            "opacus.optimizers.DPOptimizer.add_noise",
            url=doc("optim/dp_optimizer.html", f"{_OPT}.add_noise"),
        ),
        Api(
            "opacus.optimizers.DPOptimizer.scale_grad",
            url=doc("optim/dp_optimizer.html", f"{_OPT}.scale_grad"),
        ),
        Api(
            "opacus.optimizers.DPOptimizer.pre_step",
            url=doc("optim/dp_optimizer.html", f"{_OPT}.pre_step"),
        ),
        Api(
            "opacus.optimizers.DPOptimizer.grad_samples",
            url=doc("optim/dp_optimizer.html", f"{_OPT}.grad_samples"),
        ),
        Api(
            "opacus.optimizers.DPOptimizer.zero_grad",
            url=doc("optim/dp_optimizer.html", f"{_OPT}.zero_grad"),
        ),
        Api(
            "opacus.optimizers.DPPerLayerOptimizer",
            url=doc(
                "optim/dp_per_layer_optimizer.html",
                "opacus.optimizers.perlayeroptimizer.DPPerLayerOptimizer",
            ),
        ),
        Api("opacus.optimizers.AdaClipDPOptimizer", url=doc("optim/optimizers.html")),
        Api(
            "opacus.utils.tensor_utils.unfold2d",
            url=doc("utils/tensor_utils.html", "opacus.utils.tensor_utils.unfold2d"),
        ),
        Api(
            "opacus.utils.tensor_utils.calc_sample_norms",
            url=doc("utils/tensor_utils.html", "opacus.utils.tensor_utils.calc_sample_norms"),
        ),
        Api(
            "opacus.utils.module_utils.trainable_parameters",
            url=doc("utils/module_utils.html", "opacus.utils.module_utils.trainable_parameters"),
        ),
        Api(
            "opacus.utils.module_utils.clone_module",
            url=doc("utils/module_utils.html", "opacus.utils.module_utils.clone_module"),
        ),
        Api(
            "opacus.utils.module_utils.are_state_dict_equal",
            url=doc("utils/module_utils.html", "opacus.utils.module_utils.are_state_dict_equal"),
        ),
    ),
    docs=(
        "https://opacus.ai/api/grad_sample_module.html",
        "https://opacus.ai/api/optim/dp_optimizer.html",
        "https://opacus.ai/tutorials/",
        "https://arxiv.org/abs/1905.03871",
    ),
)

MODES = ("hooks", "functorch", "ew")


def small_cnn(seed: int = 0) -> nn.Sequential:
    """Conv -> GroupNorm -> ReLU -> Linear on 16x16 images.

    GroupNorm instead of BatchNorm: batch norm mixes the examples of a batch,
    so an example's gradient would depend on the others and could not be
    clipped on its own (opacus/04 shows the validator that enforces this).
    """
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Conv2d(1, 4, 3, padding=1),
        nn.GroupNorm(2, 4),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(4),
        nn.Flatten(),
        nn.Linear(4 * 4 * 4, 3),
    )


def _wrap(model: nn.Module, mode: str) -> Any:
    if mode == "hooks":
        return opacus.GradSampleModule(model)
    if mode == "functorch":
        # Every layer goes through torch.func instead of Opacus's own rules.
        return opacus.GradSampleModule(model, force_functorch=True)
    if mode == "ew":
        return grad_sample.GradSampleModuleExpandedWeights(model)
    raise ValueError(f"unknown mode {mode!r}")


@demo("Per-sample gradients: three Opacus modes, torch.func and a loop")
def per_sample_gradients(batch: int = 16, seed: int = 0) -> dict[str, Any]:
    """The same per-example gradients, five ways.

    Opacus stores them in `p.grad_sample`, shape (batch, *p.shape), next to
    the usual summed `p.grad`. With `loss_reduction="mean"` (the default)
    Opacus multiplies by the batch size so that grad_sample holds each
    example's own gradient, not its share of the mean. The reference is
    torch.func: vmap over grad of a single-example loss.
    """
    x, y = data.shapes_images(batch, seed=seed)
    reference = small_cnn(seed)
    params = {k: v.detach() for k, v in reference.named_parameters()}

    def one_loss(p: dict[str, torch.Tensor], xi: torch.Tensor, yi: torch.Tensor) -> torch.Tensor:
        out = functional_call(reference, p, (xi[None],))
        return nn.functional.cross_entropy(out, yi[None])

    rows, results = [], {}
    with one_thread(), quiet():
        start = time.perf_counter()
        results["torch.func vmap(grad)"] = vmap(grad(one_loss), in_dims=(None, 0, 0))(params, x, y)
        rows.append({"method": "torch.func vmap(grad)", "seconds": time.perf_counter() - start})
        start = time.perf_counter()
        loop = [grad(one_loss)(params, x[i], y[i]) for i in range(batch)]
        results["loop"] = {k: torch.stack([g[k] for g in loop]) for k in params}
        rows.append({"method": "loop over examples", "seconds": time.perf_counter() - start})
        for mode in MODES:
            model = _wrap(small_cnn(seed), mode)
            start = time.perf_counter()
            nn.functional.cross_entropy(model(x), y).backward()
            seconds = time.perf_counter() - start
            # The wrapped module's parameter names gain a "_module." prefix.
            results[mode] = {
                name.removeprefix("_module."): p.grad_sample.detach()
                for name, p in model.named_parameters()
            }
            rows.append(
                {
                    "method": f"GradSampleModule, {mode}",
                    "class": type(model).__name__,
                    "get_gsm_class": grad_sample.get_gsm_class(mode).__name__,
                    "seconds": seconds,
                }
            )
    truth = results["torch.func vmap(grad)"]
    for row, key in zip(rows, ["torch.func vmap(grad)", "loop", *MODES], strict=True):
        row["max |difference| to torch.func"] = max(
            float((results[key][k] - truth[k]).abs().max()) for k in truth
        )
    return {
        "rows": rows,
        "grad_sample shapes": {k: tuple(v.shape) for k, v in results["hooks"].items()},
        "per-sample norms (hooks)": torch.stack(
            [v.flatten(1).norm(dim=1) for v in results["hooks"].values()]
        ).norm(dim=0),
    }


@demo("One DPOptimizer step, taken apart")
def dp_step(
    noise_multiplier: float = 1.0, max_grad_norm: float = 0.5, batch: int = 64, seed: int = 0
) -> dict[str, Any]:
    """Clip, sum, add noise, divide: the four parts of DPOptimizer.step.

    1. Each example's gradient (over all parameters, as one vector) is
       scaled down to norm max_grad_norm if it is longer (clip_and_accumulate).
    2. The clipped gradients are summed (p.summed_grad).
    3. Gaussian noise with std noise_multiplier x max_grad_norm is added
       (add_noise): the std matches the most one example can contribute.
    4. The result is divided by the expected batch size (scale_grad), not the
       actual one, because under Poisson sampling the actual size itself
       depends on who is in the batch.
    `pre_step` runs all of them; then the wrapped optimizer's step uses p.grad.
    """
    d = moon_splits(seed=seed)
    x, y = d["x"][:batch], d["y"][:batch]
    model = opacus.GradSampleModule(mlp(seed))
    optimizer = optimizers.DPOptimizer(
        torch.optim.SGD(model.parameters(), lr=0.1),
        noise_multiplier=noise_multiplier,
        max_grad_norm=max_grad_norm,
        expected_batch_size=batch,
        generator=torch.Generator().manual_seed(seed),
    )
    with one_thread(), quiet():
        nn.functional.cross_entropy(model(x), y).backward()
        # grad_samples: one (batch, *shape) tensor per parameter.
        flat = torch.cat([g.flatten(1) for g in optimizer.grad_samples], dim=1)
        norms = flat.norm(dim=1)
        clipped = flat * (max_grad_norm / (norms + 1e-6)).clamp(max=1.0)[:, None]
        optimizer.clip_and_accumulate()
        summed = torch.cat([p.summed_grad.flatten() for p in optimizer.params])
        optimizer.add_noise()
        noisy = torch.cat([p.grad.flatten() for p in optimizer.params])
        optimizer.scale_grad()
        final = torch.cat([p.grad.flatten() for p in optimizer.params])
        plain = flat.mean(0)
        optimizer.zero_grad()
    return {
        "per-sample norms": norms,
        "clipped norms": clipped.norm(dim=1),
        "share of examples clipped": float((norms > max_grad_norm).float().mean()),
        "summed_grad equals the manual sum of clipped gradients": bool(
            torch.allclose(summed, clipped.sum(0), atol=1e-5)
        ),
        "norm of the clipped sum": float(summed.norm()),
        "norm of the noise": float((noisy - summed).norm()),
        "expected noise norm (std x sqrt(params))": noise_multiplier
        * max_grad_norm
        * flat.shape[1] ** 0.5,
        "final gradient equals (sum + noise) / batch": bool(
            torch.allclose(final, noisy / batch, atol=1e-6)
        ),
        "cosine(final gradient, non-private mean gradient)": float(
            nn.functional.cosine_similarity(final, plain, dim=0)
        ),
        "parameters": flat.shape[1],
    }


@demo("DPPerLayerOptimizer: one threshold per parameter")
def per_layer_clipping(
    max_grad_norm: float = 0.5, batch: int = 64, seed: int = 0
) -> dict[str, Any]:
    """Clip each parameter's per-sample gradient against its own threshold.

    Flat clipping lets one large layer use up the whole norm budget.
    Per-layer clipping gives every parameter tensor its own threshold c_i;
    the overall per-example norm is then at most sqrt(sum c_i^2), which is
    what the noise is calibrated to. The thresholds here are equal shares
    of `max_grad_norm`.
    """
    d = moon_splits(seed=seed)
    x, y = d["x"][:batch], d["y"][:batch]
    model = opacus.GradSampleModule(mlp(seed))
    names = [name for name, _ in module_utils.trainable_parameters(model)]
    # Equal shares whose squares add up to max_grad_norm squared, so the
    # overall bound (and the noise it implies) equals the flat case.
    thresholds = [max_grad_norm / len(names) ** 0.5] * len(names)
    optimizer = optimizers.DPPerLayerOptimizer(
        torch.optim.SGD(model.parameters(), lr=0.1),
        noise_multiplier=0.0,
        max_grad_norm=thresholds,
        expected_batch_size=batch,
    )
    with one_thread(), quiet():
        nn.functional.cross_entropy(model(x), y).backward()
        before = [g.flatten(1).norm(dim=1) for g in optimizer.grad_samples]
        after = [b.clamp(max=c) for b, c in zip(before, thresholds, strict=True)]
        optimizer.clip_and_accumulate()
        sums_match = all(
            torch.allclose(
                p.summed_grad,
                torch.einsum("i,i...", (c / (b + 1e-6)).clamp(max=1.0), p.grad_sample),
                atol=1e-5,
            )
            for p, b, c in zip(optimizer.params, before, thresholds, strict=True)
        )
        optimizer.zero_grad()
    rows = [
        {
            "parameter": name,
            "threshold": c,
            "median norm before": float(b.median()),
            "share clipped": float((b > c).float().mean()),
            "max norm after": float(a.max()),
        }
        for name, b, a, c in zip(names, before, after, thresholds, strict=True)
    ]
    overall = torch.stack(after).norm(dim=0)
    return {
        "rows": rows,
        "largest overall per-sample norm after clipping": float(overall.max()),
        "bound sqrt(sum c_i^2)": sum(c * c for c in thresholds) ** 0.5,
        "summed_grad matches per-parameter clipping": sums_match,
    }


@demo("AdaClipDPOptimizer: the clipping bound adapts", slow=True, fast={"steps": 20})
def adaptive_clipping(
    target_quantile: float = 0.5,
    start_bound: float = 5.0,
    steps: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Learn the clipping threshold instead of guessing it.

    After every step the bound moves geometrically toward the value that
    leaves `target_unclipped_quantile` of the examples unclipped. The count
    of unclipped examples is itself noised (std `unclipped_num_std`), since
    it leaks information too, which is why Opacus requires
    noise_multiplier < 2 x unclipped_num_std.
    """
    d = moon_splits(seed=seed)
    model = opacus.GradSampleModule(mlp(seed))
    optimizer = optimizers.AdaClipDPOptimizer(
        torch.optim.SGD(model.parameters(), lr=0.2),
        noise_multiplier=0.5,
        target_unclipped_quantile=target_quantile,
        clipbound_learning_rate=0.2,
        max_clipbound=10.0,
        min_clipbound=0.01,
        unclipped_num_std=1.0,
        max_grad_norm=start_bound,
        expected_batch_size=32,
        generator=torch.Generator().manual_seed(seed),
    )
    # Uniform random batches of 32; the bound is read before each step,
    # because step() updates it from this batch's (noisy) unclipped count.
    g = torch.Generator().manual_seed(seed)
    bounds, medians, unclipped = [], [], []
    with one_thread(), quiet():
        for _ in range(steps):
            idx = torch.randint(0, len(d["x"]), (32,), generator=g)
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(d["x"][idx]), d["y"][idx]).backward()
            norms = torch.cat([s.flatten(1) for s in optimizer.grad_samples], 1).norm(dim=1)
            bounds.append(float(optimizer.max_grad_norm))
            medians.append(float(norms.quantile(1 - target_quantile)))
            unclipped.append(float((norms <= optimizer.max_grad_norm).float().mean()))
            optimizer.step()
    return {
        "clipping bound": bounds,
        "per-sample norm at the target quantile": medians,
        "share unclipped": unclipped,
        "final bound": bounds[-1],
        "mean share unclipped over the last half": sum(unclipped[steps // 2 :])
        / len(unclipped[steps // 2 :]),
    }


@demo("A convolution's per-sample gradient by hand, with the tensor utilities")
def conv_by_hand(batch: int = 4, seed: int = 0) -> dict[str, Any]:
    """How the hooks compute a Conv2d per-sample gradient without a loop.

    A convolution is a matrix product between the weight and the unfolded
    input patches (unfold2d). Its weight gradient for example n is then
    backprop_n @ patches_n^T, which einsum computes for all n at once from
    two tensors the hooks capture: the layer input (forward hook) and the
    gradient of its output (backward hook). calc_sample_norms then gives each
    example's gradient norm per parameter.
    """
    x, y = data.shapes_images(batch, seed=seed)
    model = opacus.GradSampleModule(small_cnn(seed))
    conv = model._module[0]
    captured: dict[str, torch.Tensor] = {}
    handles = [
        conv.register_forward_hook(lambda m, i, o: captured.__setitem__("input", i[0].detach())),
        conv.register_full_backward_hook(
            lambda m, gi, go: captured.__setitem__("backprops", go[0].detach())
        ),
    ]
    try:
        with one_thread(), quiet():
            nn.functional.cross_entropy(model(x), y).backward()
    finally:
        for h in handles:
            h.remove()
    patches = tensor_utils.unfold2d(
        captured["input"], kernel_size=(3, 3), padding=(1, 1), stride=(1, 1), dilation=(1, 1)
    )
    # backprops: (N, out, H*W); patches: (N, in*3*3, H*W). The batch size
    # factor undoes the mean reduction of the loss, as Opacus does.
    backprops = captured["backprops"].flatten(2) * batch
    by_hand = torch.einsum("noq,npq->nop", backprops, patches).reshape(
        conv.weight.grad_sample.shape
    )
    norms = tensor_utils.calc_sample_norms(
        [(n, p.grad_sample) for n, p in model.named_parameters()], flat=False
    )
    clone = module_utils.clone_module(model._module)
    return {
        "unfolded patches shape (N, C*k*k, positions)": tuple(patches.shape),
        "grad_sample shape": tuple(conv.weight.grad_sample.shape),
        "max |by hand - Opacus|": float((by_hand - conv.weight.grad_sample).abs().max()),
        "per-parameter sample norms (first example)": [float(n[0]) for n in norms],
        "clone_module gives an equal state dict": module_utils.are_state_dict_equal(
            clone.state_dict(), model._module.state_dict()
        ),
    }
