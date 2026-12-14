"""core/21 · Activations, normalization, dropout and linear layers.

These are the small layers between the big ones, and they decide whether a deep
network trains at all: the activation sets how gradients pass, normalization
keeps signals in a usable range, dropout regularizes. Each of them has a
train/eval or an axis subtlety that produces silent bugs, so this topic plots
every curve and shows every axis.

Docs: https://docs.pytorch.org/docs/2.15/nn.html#non-linear-activations-weighted-sum-nonlinearity
      https://docs.pytorch.org/docs/2.15/nn.html#normalization-layers
      https://docs.pytorch.org/docs/2.15/nn.functional.html
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/21",
    title="Activations, normalization, dropout and linear layers",
    summary=(
        "Every activation with its derivative, the softmax family and "
        "temperature, which axes each normalization layer averages over and how "
        "BatchNorm differs between train and eval, dropout masks and scaling, the "
        "linear layers, and the low-precision matmul functions."
    ),
    apis=(
        Api("torch.nn.ReLU"),
        Api("torch.nn.ReLU6"),
        Api("torch.nn.LeakyReLU"),
        Api("torch.nn.PReLU"),
        Api("torch.nn.RReLU"),
        Api("torch.nn.Threshold"),
        Api("torch.nn.ELU"),
        Api("torch.nn.CELU"),
        Api("torch.nn.SELU"),
        Api("torch.nn.GELU"),
        Api("torch.nn.SiLU"),
        Api("torch.nn.Mish"),
        Api("torch.nn.Softplus"),
        Api("torch.nn.Hardswish"),
        Api("torch.nn.Sigmoid"),
        Api("torch.nn.Hardsigmoid"),
        Api("torch.nn.Tanh"),
        Api("torch.nn.Hardtanh"),
        Api("torch.nn.Softsign"),
        Api("torch.nn.LogSigmoid"),
        Api("torch.nn.Hardshrink"),
        Api("torch.nn.Softshrink"),
        Api("torch.nn.Tanhshrink"),
        Api("torch.nn.GLU"),
        Api("torch.nn.Softmax"),
        Api("torch.nn.LogSoftmax"),
        Api("torch.nn.Softmin"),
        Api("torch.nn.Softmax2d"),
        Api("torch.nn.AdaptiveLogSoftmaxWithLoss"),
        Api("torch.nn.BatchNorm1d"),
        Api("torch.nn.BatchNorm2d"),
        Api("torch.nn.BatchNorm3d"),
        Api("torch.nn.LazyBatchNorm1d"),
        Api("torch.nn.LazyBatchNorm2d"),
        Api("torch.nn.LazyBatchNorm3d"),
        Api("torch.nn.GroupNorm"),
        Api("torch.nn.SyncBatchNorm"),
        Api("torch.nn.InstanceNorm1d"),
        Api("torch.nn.InstanceNorm2d"),
        Api("torch.nn.InstanceNorm3d"),
        Api("torch.nn.LazyInstanceNorm1d"),
        Api("torch.nn.LazyInstanceNorm2d"),
        Api("torch.nn.LazyInstanceNorm3d"),
        Api("torch.nn.LayerNorm"),
        Api("torch.nn.LocalResponseNorm"),
        Api("torch.nn.RMSNorm"),
        Api("torch.nn.Dropout"),
        Api("torch.nn.Dropout1d"),
        Api("torch.nn.Dropout2d"),
        Api("torch.nn.Dropout3d"),
        Api("torch.nn.AlphaDropout"),
        Api("torch.nn.FeatureAlphaDropout"),
        Api("torch.nn.Identity"),
        Api("torch.nn.Linear"),
        Api("torch.nn.Bilinear"),
        Api("torch.nn.LazyLinear"),
        Api("torch.nn.functional.relu"),
        Api("torch.nn.functional.relu_"),
        Api("torch.nn.functional.relu6"),
        Api("torch.nn.functional.leaky_relu"),
        Api("torch.nn.functional.leaky_relu_"),
        Api("torch.nn.functional.prelu"),
        Api("torch.nn.functional.rrelu"),
        Api("torch.nn.functional.rrelu_"),
        Api("torch.nn.functional.threshold"),
        Api("torch.nn.functional.threshold_"),
        Api("torch.nn.functional.elu"),
        Api("torch.nn.functional.elu_"),
        Api("torch.nn.functional.celu"),
        Api("torch.nn.functional.selu"),
        Api("torch.nn.functional.gelu"),
        Api("torch.nn.functional.silu"),
        Api("torch.nn.functional.mish"),
        Api("torch.nn.functional.softplus"),
        Api("torch.nn.functional.hardswish"),
        Api("torch.nn.functional.sigmoid"),
        Api("torch.nn.functional.hardsigmoid"),
        Api("torch.nn.functional.tanh"),
        Api("torch.nn.functional.hardtanh"),
        Api("torch.nn.functional.hardtanh_"),
        Api("torch.nn.functional.softsign"),
        Api("torch.nn.functional.logsigmoid"),
        Api("torch.nn.functional.hardshrink"),
        Api("torch.nn.functional.softshrink"),
        Api("torch.nn.functional.tanhshrink"),
        Api("torch.nn.functional.glu"),
        Api("torch.nn.functional.softmax"),
        Api("torch.nn.functional.softmin"),
        Api("torch.nn.functional.log_softmax"),
        Api("torch.nn.functional.gumbel_softmax"),
        Api("torch.nn.functional.batch_norm"),
        Api("torch.nn.functional.group_norm"),
        Api("torch.nn.functional.instance_norm"),
        Api("torch.nn.functional.layer_norm"),
        Api("torch.nn.functional.local_response_norm"),
        Api("torch.nn.functional.rms_norm"),
        Api("torch.nn.functional.normalize"),
        Api("torch.nn.functional.linear"),
        Api("torch.nn.functional.bilinear"),
        Api("torch.nn.functional.dropout"),
        Api("torch.nn.functional.dropout1d"),
        Api("torch.nn.functional.dropout2d"),
        Api("torch.nn.functional.dropout3d"),
        Api("torch.nn.functional.alpha_dropout"),
        Api("torch.nn.functional.feature_alpha_dropout"),
        Api("torch.nn.functional.grouped_mm"),
        Api("torch.nn.functional.scaled_mm"),
        Api("torch.nn.functional.scaled_grouped_mm"),
        Api("torch.nn.functional.scaled_addmm"),
        Api("torch.nn.functional.scaled_addmm_"),
        Api("torch.nn.functional.ScalingType"),
        Api("torch.nn.functional.SwizzleType"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/nn.html#non-linear-activations-other",
        "https://docs.pytorch.org/docs/2.15/nn.html#normalization-layers",
        "https://docs.pytorch.org/docs/2.15/nn.html#dropout-layers",
        "https://docs.pytorch.org/docs/2.15/nn.html#linear-layers",
        "https://docs.pytorch.org/docs/2.15/nn.functional.html#low-precision-functions",
    ),
)


def _activation_table(
    negative_slope: float,
    alpha: float,
    beta: float,
    limit: float,
    lambd: float,
    threshold: float,
    approximate: str,
    prelu_init: float,
) -> list[tuple[str, str, nn.Module, Any]]:
    """(family, label, layer, functional form) for every element-wise activation."""
    prelu = nn.PReLU(init=prelu_init)
    # In eval mode RReLU uses the fixed slope (lower + upper) / 2; its random
    # training behaviour is shown in `parametric_and_inplace`.
    rrelu = nn.RReLU().eval()
    return [
        ("rectifiers", "ReLU", nn.ReLU(), F.relu),
        ("rectifiers", "ReLU6", nn.ReLU6(), F.relu6),
        (
            "rectifiers",
            f"LeakyReLU({negative_slope:g})",
            nn.LeakyReLU(negative_slope),
            lambda x: F.leaky_relu(x, negative_slope),
        ),
        (
            "rectifiers",
            f"PReLU(init={prelu_init:g})",
            prelu,
            lambda x: F.prelu(x, prelu.weight),
        ),
        (
            "rectifiers",
            "RReLU (eval)",
            rrelu,
            lambda x: F.rrelu(x, rrelu.lower, rrelu.upper, training=False),
        ),
        (
            "rectifiers",
            f"Threshold({threshold:g}, -1)",
            nn.Threshold(threshold, -1.0),
            lambda x: F.threshold(x, threshold, -1.0),
        ),
        ("smooth rectifiers", f"ELU({alpha:g})", nn.ELU(alpha), lambda x: F.elu(x, alpha)),
        ("smooth rectifiers", f"CELU({alpha:g})", nn.CELU(alpha), lambda x: F.celu(x, alpha)),
        ("smooth rectifiers", "SELU", nn.SELU(), F.selu),
        (
            "smooth rectifiers",
            f"GELU({approximate})",
            nn.GELU(approximate=approximate),
            lambda x: F.gelu(x, approximate=approximate),
        ),
        ("smooth rectifiers", "SiLU", nn.SiLU(), F.silu),
        ("smooth rectifiers", "Mish", nn.Mish(), F.mish),
        (
            "smooth rectifiers",
            f"Softplus(beta={beta:g})",
            nn.Softplus(beta=beta),
            lambda x: F.softplus(x, beta=beta),
        ),
        ("smooth rectifiers", "Hardswish", nn.Hardswish(), F.hardswish),
        ("squashing", "Sigmoid", nn.Sigmoid(), F.sigmoid),
        ("squashing", "Hardsigmoid", nn.Hardsigmoid(), F.hardsigmoid),
        ("squashing", "Tanh", nn.Tanh(), F.tanh),
        (
            "squashing",
            f"Hardtanh(±{limit:g})",
            nn.Hardtanh(-limit, limit),
            lambda x: F.hardtanh(x, -limit, limit),
        ),
        ("squashing", "Softsign", nn.Softsign(), F.softsign),
        ("squashing", "LogSigmoid", nn.LogSigmoid(), F.logsigmoid),
        (
            "shrinkage",
            f"Hardshrink({lambd:g})",
            nn.Hardshrink(lambd),
            lambda x: F.hardshrink(x, lambd),
        ),
        (
            "shrinkage",
            f"Softshrink({lambd:g})",
            nn.Softshrink(lambd),
            lambda x: F.softshrink(x, lambd),
        ),
        ("shrinkage", "Tanhshrink", nn.Tanhshrink(), F.tanhshrink),
    ]


@demo("Every activation with its derivative")
def activation_gallery(
    negative_slope: float = 0.1,
    alpha: float = 1.0,
    beta: float = 1.0,
    limit: float = 1.0,
    lambd: float = 0.5,
    threshold: float = 1.0,
    approximate: str = "none",
    prelu_init: float = 0.25,
    x_range: float = 7.0,
    points: int = 201,
) -> dict[str, Any]:
    """Each element-wise activation on a grid, with the derivative autograd computes.

    The derivative is the part that matters for training: where it is zero no
    gradient passes (dead ReLU units, saturated sigmoids), where it exceeds one
    signals can grow. Plotting it next to the function makes both visible.
    """
    table = _activation_table(
        negative_slope, alpha, beta, limit, lambd, threshold, approximate, prelu_init
    )
    grid = torch.linspace(-x_range, x_range, points)
    families: dict[str, dict[str, dict[str, list[float]]]] = {}
    summary = []
    for family, label, layer, functional in table:
        x = grid.clone().requires_grad_()
        y = layer(x)
        # Each output depends on one input only, so the gradient of the sum is
        # the element-wise derivative: one backward pass gives the whole curve.
        (dy,) = torch.autograd.grad(y.sum(), x)
        y = y.detach()
        families.setdefault(family, {})[label] = {"f(x)": y.tolist(), "f'(x)": dy.tolist()}
        summary.append(
            {
                "activation": label,
                "family": family,
                "min": float(y.min()),
                "max": float(y.max()),
                "f(0)": float(layer(torch.zeros(1)).item()),
                # Share of the grid where no gradient passes at all.
                "zero-gradient share": float((dy == 0).float().mean()),
                "max slope": float(dy.max()),
                "monotonic": bool((y[1:] >= y[:-1] - 1e-6).all()),
                "functional == module": bool(torch.allclose(functional(grid), y)),
            }
        )
    return {"x": grid.tolist(), "families": families, "summary": summary}


@demo("Learnable, random, gated and in-place activations")
def parametric_and_inplace(channels: int = 3, seed: int = 0) -> dict[str, Any]:
    """The activations that are more than a fixed curve.

    PReLU learns its negative slope, RReLU draws a random one per element while
    training, GLU uses half of its input as a gate for the other half, and the
    trailing-underscore functions overwrite their input to save memory.
    """
    torch.manual_seed(seed)
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    out: dict[str, Any] = {}

    # PReLU: one slope for all channels by default, or one per channel.
    shared, per_channel = nn.PReLU(), nn.PReLU(num_parameters=channels)
    out["PReLU() parameters"] = shared.weight.numel()
    out[f"PReLU(num_parameters={channels}) parameters"] = per_channel.weight.numel()
    shared(x).sum().backward()
    # The slope gets a gradient like any weight: the sum of the negative inputs.
    out["d(sum PReLU(x)) / d(slope)"] = float(shared.weight.grad)

    rrelu = nn.RReLU(lower=0.1, upper=0.5)
    negatives = torch.full((6,), -1.0)
    # Training: each element gets its own slope from U(lower, upper), a
    # regularizer. Eval: the fixed mean slope, so inference is deterministic.
    out["RReLU train: -1 maps to"] = [round(v, 3) for v in rrelu(negatives).tolist()]
    out["RReLU eval: -1 maps to"] = rrelu.eval()(negatives).tolist()
    out["F.rrelu(training=True) is random too"] = bool(
        F.rrelu(negatives, 0.1, 0.5, training=True).unique().numel() > 1
    )

    # GLU halves the chosen dimension: first half * sigmoid(second half).
    pair = torch.tensor([[1.0, 2.0, 0.0, 100.0]])
    out["GLU([1, 2 | 0, 100])"] = nn.GLU(dim=-1)(pair).tolist()
    out["F.glu == GLU"] = bool(torch.equal(F.glu(pair, dim=-1), nn.GLU()(pair)))

    # In-place variants return the same tensor object they were given.
    inplace = {}
    for name, fn in (
        ("relu_", F.relu_),
        ("leaky_relu_", lambda t: F.leaky_relu_(t, 0.1)),
        ("elu_", F.elu_),
        ("hardtanh_", F.hardtanh_),
        ("threshold_", lambda t: F.threshold_(t, 0.5, 0.0)),
        ("rrelu_", lambda t: F.rrelu_(t, training=False)),
    ):
        t = x.clone()
        result = fn(t)
        inplace[f"F.{name}"] = {"same tensor": result is t, "input is now": t.tolist()}
    out["in-place functions"] = inplace
    module_input = x.clone()
    nn.ReLU(inplace=True)(module_input)
    out["nn.ReLU(inplace=True) changed its input"] = module_input.tolist()

    # The price of in-place: autograd may still need the value that was
    # overwritten. Sigmoid's backward uses its own output; ReLU in place destroys it.
    w = torch.ones(3, requires_grad=True)
    s = torch.sigmoid(w)
    F.relu_(s)
    try:
        s.sum().backward()
        out["sigmoid then relu_ then backward"] = "worked"
    except RuntimeError as err:
        out["sigmoid then relu_ then backward"] = "RuntimeError: " + str(err).split(":")[0]
    return out


@demo("Softmax, LogSoftmax, Softmin, Softmax2d and temperature")
def softmax_family(temperature: float = 1.0, seed: int = 0) -> dict[str, Any]:
    """Turn scores into a distribution, and sharpen or flatten it by scaling.

    There is no temperature argument: dividing the logits by T before the
    softmax is the whole mechanism. T below 1 sharpens toward the arg-max, T
    above 1 flattens toward uniform.
    """
    logits = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0])
    scaled = logits / temperature
    soft = nn.Softmax(dim=-1)(scaled)
    log_soft = nn.LogSoftmax(dim=-1)(scaled)
    soft_min = nn.Softmin(dim=-1)(scaled)
    entropy = -(soft * log_soft).sum()

    # LogSoftmax exists because log(softmax(x)) is not safe: softmax underflows
    # to exactly 0 for a very negative logit and the log gives -inf.
    extreme = torch.tensor([0.0, -200.0])
    naive = torch.log(F.softmax(extreme, dim=-1))
    stable = F.log_softmax(extreme, dim=-1)

    # Softmax2d: softmax over the channel dimension at every pixel (C, H, W).
    image = torch.arange(12.0).view(3, 2, 2)
    per_pixel = nn.Softmax2d()(image)

    # Gumbel-softmax: a differentiable sample from the categorical distribution.
    torch.manual_seed(seed)
    sample_soft = F.gumbel_softmax(logits, tau=temperature)
    param = logits.clone().requires_grad_()
    sample_hard = F.gumbel_softmax(param, tau=temperature, hard=True)
    (sample_hard * torch.arange(5.0)).sum().backward()
    return {
        "logits": logits.tolist(),
        "distributions": {
            "softmax(logits / T)": soft.tolist(),
            "softmin(logits / T)": soft_min.tolist(),
            "gumbel_softmax sample (soft)": sample_soft.tolist(),
            "gumbel_softmax sample (hard)": sample_hard.tolist(),
        },
        "facts": {
            "sum of softmax": float(soft.sum()),
            "entropy (nats); uniform would be": (float(entropy), float(torch.tensor(5.0).log())),
            "max probability": float(soft.max()),
            "softmin(x) == softmax(-x)": bool(torch.allclose(soft_min, F.softmax(-scaled, dim=-1))),
            "F.softmin == nn.Softmin": bool(torch.equal(F.softmin(scaled, dim=-1), soft_min)),
            "log(softmax([0, -200]))": naive.tolist(),
            "log_softmax([0, -200])": stable.tolist(),
            "Softmax2d: sums over channels are 1": bool(
                torch.allclose(per_pixel.sum(dim=0), torch.ones(2, 2))
            ),
            "Softmax2d == Softmax(dim=-3)": bool(torch.equal(per_pixel, nn.Softmax(dim=-3)(image))),
            # hard=True returns an exact one-hot vector but passes the soft
            # sample's gradient (the straight-through trick).
            "hard sample is one-hot": bool(sample_hard.sum() == 1 and sample_hard.max() == 1),
            "hard sample still has a gradient": bool(param.grad.abs().sum() > 0),
        },
    }


@demo("AdaptiveLogSoftmaxWithLoss: a cheaper softmax for huge vocabularies")
def adaptive_log_softmax(
    classes: int = 1000, features: int = 64, div_value: float = 4.0, seed: int = 0
) -> dict[str, Any]:
    """Split the classes into a frequent head and rarer tail clusters.

    Frequent classes get full-size weights; each tail cluster gets a projection
    that is `div_value` times narrower than the one before. A target in the head
    costs one small softmax; only tail targets pay for a second one. It assumes
    class 0 is the most frequent and the labels are sorted by frequency.
    """
    torch.manual_seed(seed)
    cutoffs = [classes // 10, classes // 2]
    layer = nn.AdaptiveLogSoftmaxWithLoss(features, classes, cutoffs=cutoffs, div_value=div_value)
    x = torch.randn(6, features)
    target = torch.tensor([0, 1, cutoffs[0] - 1, cutoffs[0], cutoffs[1], classes - 1])
    # The module is a layer and a loss in one: it returns the log-probability
    # of each target and their mean negative as the loss.
    result = layer(x, target)
    full = layer.log_prob(x)
    return {
        "cutoffs": cutoffs,
        "head outputs (head classes + one per tail cluster)": layer.head.out_features,
        "tail cluster projection widths": [tail[0].out_features for tail in layer.tail],
        "parameters": sum(p.numel() for p in layer.parameters()),
        "parameters of a full Linear(features, classes)": features * classes,
        "forward returns": type(result).__name__ + str(tuple(result._fields)),
        "output shape (log-prob of each target)": tuple(result.output.shape),
        "loss == -mean(output)": bool(torch.isclose(result.loss, -result.output.mean())),
        "log_prob shape (all classes)": tuple(full.shape),
        "log_prob rows are distributions": bool(
            torch.allclose(full.exp().sum(dim=1), torch.ones(6), atol=1e-4)
        ),
        "output == log_prob gathered at the target": bool(
            torch.allclose(full.gather(1, target[:, None])[:, 0], result.output, atol=1e-5)
        ),
        "predict == log_prob.argmax": bool(torch.equal(layer.predict(x), full.argmax(dim=1))),
    }


@demo("Which values does each normalization layer pool together?")
def norm_axes(batch: int = 4, channels: int = 6, groups: int = 2, seed: int = 0) -> dict[str, Any]:
    """Find the statistics group of each layer by asking autograd.

    The input has shape (batch, channels, length). For one output element the
    gradient with respect to the input is non-zero exactly at the entries that
    were used to normalize it. Summed over `length`, that gives a batch x
    channels map of "who is in my group": a column for BatchNorm, a row for
    LayerNorm, a single cell for InstanceNorm, part of a row for GroupNorm.
    """
    g = torch.Generator().manual_seed(seed)
    length = 5
    layers: dict[str, nn.Module] = {
        "BatchNorm1d": nn.BatchNorm1d(channels),
        "LayerNorm": nn.LayerNorm([channels, length]),
        "InstanceNorm1d": nn.InstanceNorm1d(channels),
        f"GroupNorm({groups} groups)": nn.GroupNorm(groups, channels),
        "RMSNorm": nn.RMSNorm([channels, length]),
        "LocalResponseNorm(3)": nn.LocalResponseNorm(3),
    }
    sample, channel = 1, 2
    maps, rows = {}, []
    for name, layer in layers.items():
        x = torch.randn(batch, channels, length, generator=g) * 3 + 2
        x.requires_grad_()
        y = layer(x)
        (grad,) = torch.autograd.grad(y[sample, channel, 0], x)
        used = grad.abs() > 1e-9
        maps[name] = used.any(dim=2).float()
        y = y.detach()
        rows.append(
            {
                "layer": name,
                # LocalResponseNorm is the odd one: it looks at neighbouring
                # channels at the same position only, not along the length.
                "input entries one output depends on": int(used.sum()),
                # After normalization the pooled group has mean 0 and std 1;
                # which reduction shows that depends on the layer.
                "mean per channel (over batch, length)": float(y.mean(dim=(0, 2)).abs().max()),
                "mean per sample (over channels, length)": float(y.mean(dim=(1, 2)).abs().max()),
                "mean per sample and channel": float(y.mean(dim=2).abs().max()),
                "learnable parameters": sum(p.numel() for p in layer.parameters()),
                "buffers": sum(b.numel() for b in layer.buffers()),
            }
        )
    return {"maps": maps, "rows": rows, "probe": (sample, channel)}


@demo("BatchNorm: train versus eval and the running statistics", fast={"batches": 10})
def batchnorm_train_eval(
    momentum: float = 0.1, batches: int = 40, batch_size: int = 32, seed: int = 0
) -> dict[str, Any]:
    """Feed batches from N(3, 2²) and watch what BatchNorm remembers.

    In training mode the layer normalizes with the statistics of the current
    batch and nudges its running estimates toward them. In eval mode it uses
    the running estimates and nothing else. Evaluating before the estimates have
    converged, or training with tiny batches, are the two classic failures.
    """
    g = torch.Generator().manual_seed(seed)
    bn = nn.BatchNorm1d(1, momentum=momentum)
    probe = 3.0 + 2.0 * torch.randn(256, 1, generator=g)

    def eval_std() -> float:
        # What eval mode computes, written out: (x - running_mean) / sqrt(running_var + eps),
        # then the affine weight and bias (1 and 0 here). No batch statistics are involved.
        with torch.no_grad():
            return float(((probe - bn.running_mean) / (bn.running_var + bn.eps).sqrt()).std())

    means, variances, eval_stds = [float(bn.running_mean)], [float(bn.running_var)], [eval_std()]
    for _ in range(batches):
        x = 3.0 + 2.0 * torch.randn(batch_size, 1, generator=g)
        if batch_size == 1:
            break
        bn(x)
        means.append(float(bn.running_mean))
        variances.append(float(bn.running_var))
        eval_stds.append(eval_std())

    with torch.no_grad():
        by_layer = float(bn.eval()(probe).std())
    facts: dict[str, Any] = {
        "eval() output matches the formula (x - mean) / sqrt(var + eps)": abs(
            by_layer - eval_stds[-1]
        )
        < 1e-5,
        # running = (1 - momentum) * running + momentum * batch statistic.
        # Note the direction: this is the opposite of an optimizer's momentum.
        "running_mean (true mean is 3)": means[-1],
        "running_var (true variance is 4)": variances[-1],
        "num_batches_tracked": int(bn.num_batches_tracked),
        "eval-mode output std on fresh data, before any batch": eval_stds[0],
        "eval-mode output std on fresh data, at the end": eval_stds[-1],
    }
    # Batch size 1 with no other dimension: the variance of one value is undefined.
    single = nn.BatchNorm1d(4)
    try:
        single(torch.randn(1, 4, generator=g))
        facts["train mode, input (1, 4)"] = "worked"
    except ValueError as err:
        facts["train mode, input (1, 4)"] = f"ValueError: {err}"
    facts["eval mode, input (1, 4)"] = tuple(single.eval()(torch.randn(1, 4, generator=g)).shape)
    # With a length dimension there is more than one value per channel, so it
    # runs, but the "batch" statistics are now those of a single sample.
    facts["train mode, input (1, 4, 8)"] = tuple(
        nn.BatchNorm1d(4)(torch.randn(1, 4, 8, generator=g)).shape
    )
    # momentum=None switches to a plain cumulative average over all batches.
    cumulative = nn.BatchNorm1d(1, momentum=None)
    for value in (1.0, 2.0, 6.0):
        cumulative(torch.tensor([[value - 1], [value + 1]]))
    facts["momentum=None after batch means 1, 2, 6"] = float(cumulative.running_mean)
    # Without running statistics the layer always uses the batch, even in eval.
    stateless = nn.BatchNorm1d(1, track_running_stats=False).eval()
    with torch.no_grad():
        facts["track_running_stats=False: eval output mean"] = float(stateless(probe).mean().abs())
    facts["track_running_stats=False: buffers"] = len(list(stateless.buffers()))
    return {
        "running_mean": means,
        "running_var": variances,
        "eval output std": eval_stds,
        "facts": facts,
    }


@demo("All normalization classes and their functional forms")
def norm_family(seed: int = 0) -> list[dict[str, Any]]:
    """Every normalization class once, compared with its `nn.functional` twin.

    The functional forms take the statistics and weights as arguments, which is
    what `torch.func.functional_call` and hand-written layers build on.
    """
    g = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randn(*shape, generator=g)  # noqa: E731
    x1, x2, x3 = rand(4, 6, 5), rand(4, 6, 5, 5), rand(4, 6, 3, 3, 3)
    rows: list[dict[str, Any]] = []

    def add(layer: nn.Module, x: torch.Tensor, functional: Any, name: str, note: str = "") -> None:
        # Read the class name first: a lazy layer changes its class on the first call.
        label = type(layer).__name__
        y = layer(x)
        rows.append(
            {
                "layer": label,
                "input": tuple(x.shape),
                "parameters": sum(p.numel() for p in layer.parameters()),
                "buffers": [n for n, _ in layer.named_buffers()],
                "functional": name,
                "functional == module": bool(torch.allclose(functional(x), y, atol=1e-5)),
                "note": note,
            }
        )

    # Batch statistics: training=True with no running buffers reproduces a
    # freshly built layer in training mode.
    batch = lambda x: F.batch_norm(x, None, None, training=True)  # noqa: E731
    add(nn.BatchNorm1d(6), x1, batch, "F.batch_norm", "input (N, C) or (N, C, L)")
    add(nn.BatchNorm2d(6), x2, batch, "F.batch_norm", "input (N, C, H, W)")
    add(nn.BatchNorm3d(6), x3, batch, "F.batch_norm", "input (N, C, D, H, W)")
    lazy_note = "num_features inferred from the first input"
    add(nn.LazyBatchNorm1d(), x1, batch, "F.batch_norm", lazy_note)
    add(nn.LazyBatchNorm2d(), x2, batch, "F.batch_norm", lazy_note)
    add(nn.LazyBatchNorm3d(), x3, batch, "F.batch_norm", lazy_note)
    # SyncBatchNorm computes the batch statistics across all processes of a
    # distributed run (core/44). In a single process it behaves like BatchNorm.
    add(nn.SyncBatchNorm(6), x2, batch, "F.batch_norm", "cross-process statistics, see core/44")

    inst = lambda x: F.instance_norm(x)  # noqa: E731
    no_affine = "affine=False and no running stats by default"
    add(nn.InstanceNorm1d(6), x1, inst, "F.instance_norm", no_affine)
    add(nn.InstanceNorm2d(6), x2, inst, "F.instance_norm", no_affine)
    add(nn.InstanceNorm3d(6), x3, inst, "F.instance_norm", no_affine)
    # A trap: the lazy classes do not share InstanceNorm's defaults.
    lazy_inst = "lazy; defaults to affine=True, track_running_stats=True (unlike InstanceNorm)"
    add(nn.LazyInstanceNorm1d(), x1, inst, "F.instance_norm", lazy_inst)
    add(nn.LazyInstanceNorm2d(), x2, inst, "F.instance_norm", lazy_inst)
    add(nn.LazyInstanceNorm3d(), x3, inst, "F.instance_norm", lazy_inst)

    add(nn.GroupNorm(3, 6), x2, lambda x: F.group_norm(x, 3), "F.group_norm", "3 groups of 2")
    add(
        nn.LayerNorm(5),
        x1,
        lambda x: F.layer_norm(x, [5]),
        "F.layer_norm",
        "normalizes the LAST dimensions given by normalized_shape",
    )
    add(
        nn.RMSNorm(5),
        x1,
        lambda x: F.rms_norm(x, [5]),
        "F.rms_norm",
        "divides by the root mean square; no mean subtraction, no bias",
    )
    add(
        nn.LocalResponseNorm(3),
        x2,
        lambda x: F.local_response_norm(x, 3),
        "F.local_response_norm",
        "divides by activity of neighbouring channels (AlexNet)",
    )

    # convert_sync_batchnorm swaps every BatchNorm in a model for SyncBatchNorm
    # and keeps weights and statistics; it is the one-line DDP preparation step.
    model = nn.Sequential(nn.Conv2d(6, 6, 1), nn.BatchNorm2d(6), nn.ReLU())
    converted = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    rows.append(
        {
            "layer": "SyncBatchNorm.convert_sync_batchnorm(model)",
            "input": "a model with BatchNorm2d",
            "parameters": sum(p.numel() for p in converted.parameters()),
            "buffers": [n for n, _ in converted[1].named_buffers()],
            "functional": "",
            "functional == module": "",
            "note": f"layer 1 became {type(converted[1]).__name__}",
        }
    )
    # F.normalize is not a layer with statistics: it rescales vectors to unit length.
    v = rand(4, 6)
    unit = F.normalize(v, p=2.0, dim=1)
    rows.append(
        {
            "layer": "(no class)",
            "input": tuple(v.shape),
            "parameters": 0,
            "buffers": [],
            "functional": "F.normalize",
            "functional == module": bool(torch.allclose(unit.norm(dim=1), torch.ones(4))),
            "note": "unit L2 norm along dim; the check is that row norms are 1",
        }
    )
    return rows


@demo("Dropout masks and the scaling that keeps the expectation")
def dropout_masks(p: float = 0.5, seed: int = 0) -> dict[str, Any]:
    """What each dropout layer zeroes, shown on an input of all ones.

    Survivors are multiplied by 1 / (1 - p) during training, so the expected
    value of every unit is unchanged and nothing has to be rescaled at test
    time. The channel-wise variants drop whole feature maps, because
    neighbouring pixels are so correlated that dropping single ones does little.
    """
    torch.manual_seed(seed)
    ones = torch.ones(8, 8)
    channels = torch.ones(1, 8, 8)  # (N, C, L): 8 channels of length 8
    layers = {
        "Dropout: single elements": (nn.Dropout(p), ones),
        "Dropout1d: whole channels (rows)": (nn.Dropout1d(p), channels),
        "AlphaDropout": (nn.AlphaDropout(p), ones),
        "FeatureAlphaDropout: whole channels": (nn.FeatureAlphaDropout(p), channels),
    }
    masks = {name: layer(x).reshape(8, 8) for name, (layer, x) in layers.items()}

    plain = masks["Dropout: single elements"]
    big = nn.Dropout(p)(torch.ones(100_000))
    # AlphaDropout is built for SELU networks: it sets dropped units to SELU's
    # negative saturation value and then rescales, so that a standard-normal
    # input keeps mean 0 and variance 1.
    normal = torch.randn(100_000)
    alpha_out = nn.AlphaDropout(p)(normal)
    plain_out = nn.Dropout(p)(normal)

    images = torch.ones(1, 6, 4, 4)
    volumes = torch.ones(1, 6, 2, 4, 4)
    drop2d, drop3d = nn.Dropout2d(p), nn.Dropout3d(p)
    kept2d = drop2d(images).flatten(2).amax(dim=2)[0] > 0
    kept3d = drop3d(volumes).flatten(2).amax(dim=2)[0] > 0

    layer = nn.Dropout(p)
    x = torch.ones(1000)
    facts = {
        "value of a surviving unit; 1 / (1 - p)": (float(plain.max()), 1 / (1 - p) if p < 1 else 0),
        "mean of 100000 units after dropout (expectation 1)": float(big.mean()),
        "share of units dropped": float((big == 0).float().mean()),
        "Dropout2d: channels kept out of 6": int(kept2d.sum()),
        "Dropout3d: channels kept out of 6": int(kept3d.sum()),
        "AlphaDropout on N(0,1): mean, std": (float(alpha_out.mean()), float(alpha_out.std())),
        "Dropout on N(0,1): mean, std": (float(plain_out.mean()), float(plain_out.std())),
        "eval(): dropout is the identity": bool(torch.equal(layer.eval()(x), x)),
        # The functional form does not know about model.eval(): its `training`
        # flag defaults to True, so it keeps dropping at inference unless you
        # pass training=self.training.
        "F.dropout(x) default drops (training=True)": bool((F.dropout(x, p) == 0).any()),
        "F.dropout(x, training=False) is the identity": bool(
            torch.equal(F.dropout(x, p, training=False), x)
        ),
        # The alpha variants default the other way round.
        "F.alpha_dropout(x) default is the identity (training=False)": bool(
            torch.equal(F.alpha_dropout(x, p), x)
        ),
    }
    functional = {
        "F.dropout1d": tuple(F.dropout1d(channels, p, training=True).shape),
        "F.dropout2d": tuple(F.dropout2d(images, p, training=True).shape),
        "F.dropout3d": tuple(F.dropout3d(volumes, p, training=True).shape),
        "F.feature_alpha_dropout": tuple(F.feature_alpha_dropout(channels, p, training=True).shape),
    }
    return {"masks": masks, "facts": facts, "functional forms keep the shape": functional}


@demo("Linear layers: Identity, Linear, Bilinear, LazyLinear")
def linear_layers(in_features: int = 4, out_features: int = 3, seed: int = 0) -> dict[str, Any]:
    """The affine building blocks and what shapes they accept."""
    torch.manual_seed(seed)
    linear = nn.Linear(in_features, out_features)
    x = torch.randn(2, 5, in_features)
    y = linear(x)
    bilinear = nn.Bilinear(in_features, 6, out_features)
    a, b = torch.randn(2, in_features), torch.randn(2, 6)
    lazy = nn.LazyLinear(out_features)
    lazy(x)
    return {
        # The weight is stored as (out, in): y = x @ W.T + b.
        "Linear weight shape (out, in)": tuple(linear.weight.shape),
        "Linear == x @ W.T + b": bool(torch.allclose(y, x @ linear.weight.T + linear.bias)),
        # Only the last dimension is transformed; all leading ones are batch.
        "Linear on (2, 5, in) gives": tuple(y.shape),
        "F.linear == Linear": bool(torch.equal(F.linear(x, linear.weight, linear.bias), y)),
        "Linear(bias=False) parameters": sum(
            p.numel() for p in nn.Linear(in_features, out_features, bias=False).parameters()
        ),
        # Bilinear: one matrix per output, y_k = a^T W_k b + bias_k. It models
        # interactions between two inputs.
        "Bilinear weight shape (out, in1, in2)": tuple(bilinear.weight.shape),
        "Bilinear == einsum('bi,kij,bj->bk') + bias": bool(
            torch.allclose(
                bilinear(a, b),
                torch.einsum("bi,kij,bj->bk", a, bilinear.weight, b) + bilinear.bias,
                atol=1e-5,
            )
        ),
        "F.bilinear == Bilinear": bool(
            torch.equal(F.bilinear(a, b, bilinear.weight, bilinear.bias), bilinear(a, b))
        ),
        "LazyLinear inferred weight shape": tuple(lazy.weight.shape),
        # Identity ignores its constructor arguments and returns its input: a
        # placeholder for "remove this layer" (model.fc = nn.Identity()).
        "Identity returns the same tensor object": nn.Identity(54, unused="ok")(x) is x,
    }


@demo("Low-precision functions: grouped_mm and scaled_mm")
def low_precision_matmul(seed: int = 0) -> dict[str, Any]:
    """Matrix products for mixture-of-experts layers and for 8-bit floats.

    `grouped_mm` multiplies jagged groups of rows by one weight matrix per
    group in a single call. `scaled_mm` multiplies matrices stored in an 8-bit
    float format together with the scale factors that decode them. Both exist
    for GPU kernels; each part below is tried on this machine and reports the
    library's own error when the device cannot run it.
    """
    g = torch.Generator().manual_seed(seed)
    out: dict[str, Any] = {
        "ScalingType members": list(F.ScalingType.__members__),
        "SwizzleType members": list(F.SwizzleType.__members__),
    }

    def attempt(label: str, fn: Any) -> Any:
        # These kernels are only implemented for some devices and layouts. A
        # study app reports that instead of failing.
        try:
            return fn()
        except (RuntimeError, NotImplementedError, ValueError) as err:
            # The first sentence of the library's message names the missing backend.
            reason = str(err).splitlines()[0].split(". ")[0][:160]
            out[label] = f"not available here: {reason}"
            return None

    # --- grouped_mm: 12 tokens routed to 3 experts (3, 4 and 5 tokens each) ---
    tokens = torch.randn(12, 8, generator=g)
    experts = torch.randn(3, 8, 4, generator=g)
    # offs[i] is where group i ENDS; the kernel requires int32.
    offs = torch.tensor([3, 7, 12], dtype=torch.int32)
    grouped = attempt("grouped_mm", lambda: F.grouped_mm(tokens, experts, offs=offs))
    if grouped is not None:
        by_loop = torch.cat(
            [tokens[:3] @ experts[0], tokens[3:7] @ experts[1], tokens[7:] @ experts[2]]
        )
        out["grouped_mm"] = f"ran on {tokens.device.type}, output {tuple(grouped.shape)}"
        out["grouped_mm == per-expert loop"] = bool(torch.allclose(grouped, by_loop, atol=1e-5))
    batched = attempt(
        "grouped_mm with 3-D operands",
        lambda: F.grouped_mm(torch.randn(3, 4, 8, generator=g), experts),
    )
    if batched is not None:
        out["grouped_mm with 3-D operands"] = f"output {tuple(batched.shape)} (same as bmm)"

    # --- scaled_mm: quantize to float8 with one scale per tensor, then multiply ---
    # 16x16 on purpose: the grouped and block-wise kernels want sizes divisible by 16.
    a, b = torch.randn(16, 16, generator=g), torch.randn(16, 16, generator=g)
    f8 = torch.float8_e4m3fn
    top = torch.finfo(f8).max
    # Scale so that the largest entry lands on the largest representable value.
    scale_a, scale_b = a.abs().max() / top, b.abs().max() / top
    a8, b8 = (a / scale_a).to(f8), (b / scale_b).to(f8)
    out["float8_e4m3fn: bytes per element, max, eps"] = (
        a8.element_size(),
        top,
        torch.finfo(f8).eps,
    )
    exact = a @ b
    tensor_wise = attempt(
        "scaled_mm (TensorWise)",
        lambda: F.scaled_mm(
            a8,
            b8,
            scale_a,
            F.ScalingType.TensorWise,
            scale_b,
            F.ScalingType.TensorWise,
            swizzle_a=F.SwizzleType.NO_SWIZZLE,
            swizzle_b=F.SwizzleType.NO_SWIZZLE,
            output_dtype=torch.float32,
        ),
    )
    if tensor_wise is not None:
        out["scaled_mm (TensorWise)"] = f"ran on {a.device.type}, output {tuple(tensor_wise.shape)}"
        out["scaled_mm max error vs float32 matmul"] = float((tensor_wise - exact).abs().max())
        out["largest entry of the float32 result"] = float(exact.abs().max())
    # One scale per row of a and per column of b: outliers in one row no longer
    # cost precision everywhere else.
    row_a = a.abs().amax(dim=1, keepdim=True) / top
    col_b = b.abs().amax(dim=0, keepdim=True) / top
    row_wise = attempt(
        "scaled_mm (RowWise)",
        lambda: F.scaled_mm(
            (a / row_a).to(f8),
            (b / col_b).to(f8),
            row_a,
            F.ScalingType.RowWise,
            col_b,
            F.ScalingType.RowWise,
            output_dtype=torch.float32,
        ),
    )
    if row_wise is not None:
        out["scaled_mm (RowWise)"] = f"ran, max error {float((row_wise - exact).abs().max()):.3f}"

    args = (a8, b8, scale_a, F.ScalingType.TensorWise, scale_b, F.ScalingType.TensorWise)
    added = attempt("scaled_addmm", lambda: F.scaled_addmm(torch.zeros(16, 16), *args))
    if added is not None:
        out["scaled_addmm"] = f"ran, output {tuple(added.shape)}"
    accumulator = torch.zeros(16, 16)
    in_place = attempt("scaled_addmm_", lambda: F.scaled_addmm_(accumulator, *args))
    if in_place is not None:
        out["scaled_addmm_"] = f"ran in place: {in_place is accumulator}"
    half = torch.tensor([8, 16], dtype=torch.int32)
    scaled_grouped = attempt(
        "scaled_grouped_mm",
        lambda: F.scaled_grouped_mm(*args, offs=half, output_dtype=torch.bfloat16),
    )
    if scaled_grouped is not None:
        out["scaled_grouped_mm"] = f"ran, output {tuple(scaled_grouped.shape)}"
    return out
