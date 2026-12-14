"""core/25 · Initialization, parametrization and pruning.

Before the first step, the initial weights decide whether a signal survives
twenty layers or fades to nothing; during training, a parametrization can keep
a weight orthogonal or its spectral norm at one; after training, pruning and
fusion make the model smaller and cheaper. This topic covers torch.nn.init and
the torch.nn.utils toolbox around a model's parameters: parametrizations,
pruning, gradient clipping, conv/batch-norm fusion and parameter vectors.

Docs: https://docs.pytorch.org/docs/2.15/nn.init.html
      https://docs.pytorch.org/docs/2.15/nn.html#utilities
      https://docs.pytorch.org/tutorials/intermediate/parametrizations.html
      https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import math
from collections.abc import Callable, Iterator
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrizations, parametrize, prune

from torch_tour import data, training
from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/25",
    title="Initialization, parametrization and pruning",
    summary=(
        "Every torch.nn.init function, signal propagation through a deep MLP under "
        "each initialization, custom and built-in parametrizations (orthogonal, "
        "spectral_norm, weight_norm), pruning with masks and a sparsity sweep, "
        "gradient clipping, conv/linear + batch-norm fusion and other nn.utils helpers."
    ),
    apis=(
        Api("torch.nn.init.calculate_gain"),
        Api("torch.nn.init.uniform_"),
        Api("torch.nn.init.normal_"),
        Api("torch.nn.init.constant_"),
        Api("torch.nn.init.ones_"),
        Api("torch.nn.init.zeros_"),
        Api("torch.nn.init.eye_"),
        Api("torch.nn.init.dirac_"),
        Api("torch.nn.init.xavier_uniform_"),
        Api("torch.nn.init.xavier_normal_"),
        Api("torch.nn.init.kaiming_uniform_"),
        Api("torch.nn.init.kaiming_normal_"),
        Api("torch.nn.init.trunc_normal_"),
        Api("torch.nn.init.orthogonal_"),
        Api("torch.nn.init.sparse_"),
        Api("torch.nn.utils.skip_init"),
        Api("torch.nn.utils.parametrize.register_parametrization"),
        Api("torch.nn.utils.parametrize.remove_parametrizations"),
        Api("torch.nn.utils.parametrize.cached"),
        Api("torch.nn.utils.parametrize.is_parametrized"),
        Api("torch.nn.utils.parametrize.type_before_parametrizations"),
        Api("torch.nn.utils.parametrize.transfer_parametrizations_and_params"),
        Api("torch.nn.utils.parametrize.ParametrizationList"),
        Api("torch.nn.utils.parametrizations.orthogonal"),
        Api("torch.nn.utils.parametrizations.spectral_norm"),
        Api("torch.nn.utils.parametrizations.weight_norm"),
        Api("torch.nn.utils.prune.BasePruningMethod"),
        Api("torch.nn.utils.prune.PruningContainer"),
        Api("torch.nn.utils.prune.Identity"),
        Api("torch.nn.utils.prune.RandomUnstructured"),
        Api("torch.nn.utils.prune.L1Unstructured"),
        Api("torch.nn.utils.prune.RandomStructured"),
        Api("torch.nn.utils.prune.LnStructured"),
        Api("torch.nn.utils.prune.CustomFromMask"),
        Api("torch.nn.utils.prune.identity"),
        Api("torch.nn.utils.prune.random_unstructured"),
        Api("torch.nn.utils.prune.l1_unstructured"),
        Api("torch.nn.utils.prune.random_structured"),
        Api("torch.nn.utils.prune.ln_structured"),
        Api("torch.nn.utils.prune.global_unstructured"),
        Api("torch.nn.utils.prune.custom_from_mask"),
        Api("torch.nn.utils.prune.remove"),
        Api("torch.nn.utils.prune.is_pruned"),
        Api("torch.nn.utils.clip_grad_norm_"),
        Api("torch.nn.utils.clip_grad_value_"),
        Api("torch.nn.utils.clip_grads_with_norm_"),
        Api("torch.nn.utils.get_total_norm"),
        Api("torch.nn.utils.fuse_conv_bn_eval"),
        Api("torch.nn.utils.fuse_conv_bn_weights"),
        Api("torch.nn.utils.fuse_linear_bn_eval"),
        Api("torch.nn.utils.fuse_linear_bn_weights"),
        Api("torch.nn.utils.parameters_to_vector"),
        Api("torch.nn.utils.vector_to_parameters"),
        Api("torch.nn.utils.convert_conv2d_weight_memory_format"),
        Api("torch.nn.utils.convert_conv3d_weight_memory_format"),
        Api("torch.func.functional_call"),
        Api("torch.nn.Flatten"),
        Api("torch.nn.Unflatten"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/nn.init.html",
        "https://docs.pytorch.org/docs/2.15/nn.html#utilities",
        "https://docs.pytorch.org/tutorials/intermediate/parametrizations.html",
        "https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html",
    ),
)


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """Run many tiny ops on one intra-op thread, then restore the setting.

    For matrices this small, a thread pool costs more than it saves, and on a
    busy machine its waiting threads can make the demo many times slower.
    """
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(saved)


# ---------------------------------------------------------------------------
# torch.nn.init
# ---------------------------------------------------------------------------


@demo("Every torch.nn.init function on the same 64 x 64 weight")
def init_gallery(fan: int = 64, seed: int = 0) -> dict[str, Any]:
    """Fill one weight matrix with each initializer and compare statistics with theory.

    All of them work in place (trailing underscore) and under no_grad, so they
    can be applied to parameters directly. Most take a `generator`, which keeps
    initialization reproducible without touching the global RNG.
    """
    g = torch.Generator().manual_seed(seed)
    gain = nn.init.calculate_gain("relu")
    # Expected standard deviation of each scheme for a square fan x fan weight.
    inits: dict[str, tuple[Callable[[torch.Tensor], Any], float | None]] = {
        "uniform_(-1, 1)": (lambda w: nn.init.uniform_(w, -1, 1, generator=g), 1 / math.sqrt(3)),
        "normal_(0, 0.02)": (lambda w: nn.init.normal_(w, 0, 0.02, generator=g), 0.02),
        "trunc_normal_(std=1, a=-2, b=2)": (
            lambda w: nn.init.trunc_normal_(w, std=1.0, a=-2.0, b=2.0, generator=g),
            # A standard normal cut at +-2 has standard deviation ~0.880.
            0.880,
        ),
        "constant_(0.5)": (lambda w: nn.init.constant_(w, 0.5), 0.0),
        "ones_": (nn.init.ones_, 0.0),
        "zeros_": (nn.init.zeros_, 0.0),
        "eye_": (nn.init.eye_, math.sqrt((fan - 1) / fan**2)),
        "xavier_uniform_": (
            lambda w: nn.init.xavier_uniform_(w, generator=g),
            math.sqrt(2 / (fan + fan)),
        ),
        "xavier_normal_": (
            lambda w: nn.init.xavier_normal_(w, generator=g),
            math.sqrt(2 / (fan + fan)),
        ),
        "kaiming_uniform_(relu)": (
            lambda w: nn.init.kaiming_uniform_(w, nonlinearity="relu", generator=g),
            gain / math.sqrt(fan),
        ),
        "kaiming_normal_(relu)": (
            lambda w: nn.init.kaiming_normal_(w, nonlinearity="relu", generator=g),
            gain / math.sqrt(fan),
        ),
        "orthogonal_": (
            lambda w: nn.init.orthogonal_(w, generator=g),
            # Rows of an orthogonal matrix have norm 1: entries average 1/fan in square.
            1 / math.sqrt(fan),
        ),
        "sparse_(sparsity=0.9, std=0.01)": (
            lambda w: nn.init.sparse_(w, sparsity=0.9, std=0.01, generator=g),
            None,
        ),
    }
    rows, samples = [], {}
    for name, (fill, expected) in inits.items():
        w = torch.empty(fan, fan)
        fill(w)
        rows.append(
            {
                "init": name,
                "mean": round(float(w.mean()), 4),
                "std": round(float(w.std()), 4),
                "expected std": round(expected, 4) if expected is not None else "-",
                "min": round(float(w.min()), 3),
                "max": round(float(w.max()), 3),
                "fraction zero": round(float((w == 0).float().mean()), 3),
            }
        )
        samples[name] = w[:12, :12].clone()
    ortho = nn.init.orthogonal_(torch.empty(fan, fan), generator=g)
    # dirac_ makes a convolution the identity: out channel i copies in channel i.
    conv = nn.Conv2d(3, 3, 3, padding=1, bias=False)
    nn.init.dirac_(conv.weight)
    image = torch.randn(1, 3, 5, 5, generator=g)
    sparse = nn.init.sparse_(torch.empty(fan, fan), sparsity=0.9, generator=g)
    gains = {
        f"calculate_gain({n!r})": round(nn.init.calculate_gain(n), 4)
        for n in ("linear", "conv2d", "sigmoid", "tanh", "relu", "selu")
    }
    gains["calculate_gain('leaky_relu', 0.2)"] = round(nn.init.calculate_gain("leaky_relu", 0.2), 4)
    return {
        "table": rows,
        "samples": samples,
        "facts": {
            "orthogonal_: W @ W.T == I": bool(
                torch.allclose(ortho @ ortho.T, torch.eye(fan), atol=1e-5)
            ),
            "dirac_: conv(x) == x": bool(torch.allclose(conv(image), image, atol=1e-6)),
            # sparse_ zeroes the same fraction of every COLUMN, not of the whole matrix.
            "sparse_: zeros per column": sorted(
                {int((sparse[:, j] == 0).sum()) for j in range(fan)}
            ),
            **gains,
        },
    }


ACTIVATIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "linear": lambda x: x,
    "tanh": torch.tanh,
    "relu": F.relu,
    "leaky_relu": lambda x: F.leaky_relu(x, 0.01),
    "sigmoid": torch.sigmoid,
}

INITS = (
    "default (PyTorch)",
    "normal std=1",
    "normal std=0.01",
    "xavier_normal (with gain)",
    "kaiming_normal",
    "orthogonal (with gain)",
)


def _init_layer(layer: nn.Linear, init: str, activation: str, g: torch.Generator) -> None:
    """Apply one initialization scheme to a Linear layer, biases zero."""
    gain = nn.init.calculate_gain(activation, 0.01 if activation == "leaky_relu" else None)
    w = layer.weight
    if init == "default (PyTorch)":
        # What nn.Linear already did: kaiming_uniform_ with a=sqrt(5), i.e.
        # U(-1/sqrt(fan_in), 1/sqrt(fan_in)), whatever the activation.
        layer.reset_parameters()
    elif init == "normal std=1":
        nn.init.normal_(w, 0.0, 1.0, generator=g)
    elif init == "normal std=0.01":
        nn.init.normal_(w, 0.0, 0.01, generator=g)
    elif init == "xavier_normal (with gain)":
        nn.init.xavier_normal_(w, gain=gain, generator=g)
    elif init == "kaiming_normal":
        a = 0.01 if activation == "leaky_relu" else 0
        nn.init.kaiming_normal_(w, a=a, nonlinearity=activation, generator=g)
    else:
        nn.init.orthogonal_(w, gain=gain, generator=g)
    # Zero biases so the comparison is about the weights alone.
    nn.init.zeros_(layer.bias)


def _propagate(
    init: str, activation: str, depth: int, width: int, seed: int
) -> tuple[list[float], list[float]]:
    """Std of every layer's output, and of the gradient arriving at it."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    layers = [nn.Linear(width, width) for _ in range(depth)]
    for layer in layers:
        _init_layer(layer, init, activation, g)
    act = ACTIVATIONS[activation]
    h = torch.randn(128, width, generator=g)
    outputs = []
    for layer in layers:
        h = act(layer(h))
        # Keep the gradient of intermediate (non-leaf) tensors for inspection.
        h.retain_grad()
        outputs.append(h)
    # A random linear read-out as the loss: unit-scale gradients enter at the top.
    (h * torch.randn(h.shape, generator=g)).sum().backward()
    return [float(o.detach().std()) for o in outputs], [float(o.grad.std()) for o in outputs]


@demo("Signal propagation through a deep MLP")
def deep_signal(
    init: str = "default (PyTorch)",
    activation: str = "tanh",
    depth: int = 20,
    width: int = 256,
    seed: int = 0,
) -> dict[str, Any]:
    """Push a unit-variance batch through `depth` Linear + activation layers.

    Each layer multiplies the spread of the signal by roughly
    gain x std(weight) x sqrt(fan_in). Below 1 the forward signal and the
    backward gradient shrink geometrically (vanishing), above 1 they grow
    (exploding). Xavier and Kaiming pick std(weight) so that the factor is 1
    for the chosen activation; `calculate_gain` supplies the activation's part.
    """
    # Twenty small matmuls: one thread is faster than a contended pool.
    with single_thread():
        forward, backward = _propagate(init, activation, depth, width, seed)
    return {
        "layers": [str(i) for i in range(1, depth + 1)],
        "std of activations": forward,
        "std of gradients": backward,
        "last / first activation std": forward[-1] / forward[0],
        "first / last gradient std": backward[0] / backward[-1],
    }


@demo("Which initialization suits which activation")
def init_activation_grid(depth: int = 20, width: int = 128, seed: int = 0) -> dict[str, Any]:
    """Activation std after `depth` layers for every (initialization, activation) pair.

    Values near 1 (0 on the log scale) mean the signal survived. Sigmoid
    outputs are all positive (mean about 0.5), so the next layer never sees a
    centered input, and no scheme here keeps its spread near 1: one reason
    sigmoid is no longer used in hidden layers.
    """
    values = torch.zeros(len(INITS), len(ACTIVATIONS))
    # Same seed in every cell, so the cells differ only by init and activation.
    with single_thread():
        for i, init in enumerate(INITS):
            for j, activation in enumerate(ACTIVATIONS):
                forward, _ = _propagate(init, activation, depth, width, seed)
                values[i, j] = forward[-1]
    return {
        "log10 std": torch.log10(values.clamp_min(1e-30)),
        "std": values,
        "rows": list(INITS),
        "columns": list(ACTIVATIONS),
    }


@demo("Default initialization of Linear and Conv2d, and skip_init")
def default_inits(in_features: int = 64, seed: int = 0) -> dict[str, Any]:
    """What a freshly built layer contains, and how to avoid paying for it.

    Linear and ConvNd call `kaiming_uniform_(weight, a=sqrt(5))`, which works
    out to U(-1/sqrt(fan_in), 1/sqrt(fan_in)), and draw the bias from the same
    range. `skip_init` builds a module without running that initialization
    (its memory is left uninitialized), for when you overwrite it anyway.
    """
    torch.manual_seed(seed)
    linear = nn.Linear(in_features, 32).requires_grad_(False)
    conv = nn.Conv2d(in_features // 8, 16, 3).requires_grad_(False)
    conv_fan_in = conv.in_channels * 3 * 3
    bound_linear, bound_conv = 1 / math.sqrt(in_features), 1 / math.sqrt(conv_fan_in)
    with torch.no_grad():
        linear_copy = copy.deepcopy(linear)
        linear_copy.weight.fill_(5.0)
    # reset_parameters is what __init__ calls; calling it again re-draws the default.
    linear_copy.reset_parameters()
    reset_ok = bool(linear_copy.weight.abs().max() <= bound_linear)
    fresh = nn.utils.skip_init(nn.Linear, in_features, 32)
    # Typical use: skip the default, then run the init you really want.
    nn.init.orthogonal_(fresh.weight)
    nn.init.zeros_(fresh.bias)
    return {
        "Linear weight bound 1/sqrt(fan_in)": round(bound_linear, 4),
        "Linear max |weight|": round(float(linear.weight.abs().max()), 4),
        "Linear weight std (expected bound/sqrt(3))": (
            round(float(linear.weight.std()), 4),
            round(bound_linear / math.sqrt(3), 4),
        ),
        "Linear max |bias|": round(float(linear.bias.abs().max()), 4),
        "Conv2d fan_in = in_channels x kH x kW": conv_fan_in,
        "Conv2d max |weight| <= 1/sqrt(fan_in)": bool(conv.weight.abs().max() <= bound_conv),
        "skip_init module type": type(fresh).__name__,
        "after orthogonal_ init: W W^T == I": bool(
            torch.allclose(fresh.weight @ fresh.weight.T, torch.eye(32), atol=1e-5)
        ),
        "after weight.fill_(5) and reset_parameters(): max |weight| <= bound": reset_ok,
    }


# ---------------------------------------------------------------------------
# Parametrizations
# ---------------------------------------------------------------------------


class Symmetric(nn.Module):
    """Parametrize a square matrix as symmetric: build it from the upper triangle."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return x.triu() + x.triu(1).transpose(-1, -2)

    def right_inverse(self, a: torch.Tensor) -> torch.Tensor:
        # Given a (symmetric) matrix, return an unconstrained tensor that maps
        # to it. Assigning to layer.weight goes through this function.
        return a.triu()


class Scaled(nn.Module):
    """A second parametrization, chained after Symmetric: multiply by a constant."""

    def __init__(self, factor: float) -> None:
        super().__init__()
        self.factor = factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.factor * x

    def right_inverse(self, a: torch.Tensor) -> torch.Tensor:
        return a / self.factor


@demo("A custom parametrization: a weight that stays symmetric")
def custom_parametrization(steps: int = 20, leave_parametrized: bool = True) -> dict[str, Any]:
    """Store an unconstrained tensor, expose a constrained weight computed from it.

    `register_parametrization` replaces `layer.weight` by a property: reading
    it runs the parametrization on `parametrizations.weight.original`. The
    optimizer trains the original, so the constraint holds after every step
    without any projection code in the training loop.
    """
    torch.manual_seed(0)
    layer = nn.Linear(4, 4)
    symmetric = Symmetric()
    parametrize.register_parametrization(layer, "weight", symmetric)
    parametrize.register_parametrization(layer, "weight", Scaled(2.0))
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
    x, y = torch.randn(16, 4), torch.randn(16, 4)
    for _ in range(steps):
        optimizer.zero_grad()
        F.mse_loss(layer(x), y).backward()
        optimizer.step()
    weight = layer.weight.detach()

    symmetric.calls = 0
    for _ in range(3):
        layer.weight  # noqa: B018 (each access recomputes the parametrization)
    uncached = symmetric.calls
    symmetric.calls = 0
    # Inside `cached()` the weight is computed once and reused, which matters
    # when a module reads it many times per forward (for example in an RNN loop).
    with parametrize.cached():
        for _ in range(3):
            layer.weight  # noqa: B018
    cached_calls = symmetric.calls

    # Assigning a value runs right_inverse down the chain.
    with torch.no_grad():
        layer.weight = torch.eye(4)
    assigned = layer.weight.detach().clone()

    target = nn.Linear(4, 4)
    parametrize.transfer_parametrizations_and_params(layer, target, "weight")
    facts: dict[str, Any] = {
        "parameter names": [n for n, _ in layer.named_parameters()],
        "type(layer)": type(layer).__name__,
        "type_before_parametrizations(layer)": parametrize.type_before_parametrizations(
            layer
        ).__name__,
        "type(layer.parametrizations.weight)": type(layer.parametrizations.weight).__name__,
        "is a ParametrizationList": isinstance(
            layer.parametrizations.weight, parametrize.ParametrizationList
        ),
        "is_parametrized(layer, 'weight')": parametrize.is_parametrized(layer, "weight"),
        "is_parametrized(layer, 'bias')": parametrize.is_parametrized(layer, "bias"),
        f"weight symmetric after {steps} SGD steps": bool(torch.allclose(weight, weight.T)),
        "parametrization calls for 3 reads": uncached,
        "... inside parametrize.cached()": cached_calls,
        "after layer.weight = I: weight": assigned.diagonal().tolist(),
        "transfer_parametrizations_and_params: target parametrized": parametrize.is_parametrized(
            target, "weight"
        ),
        "... target weight == source weight": bool(torch.equal(target.weight, layer.weight)),
    }
    original = layer.parametrizations.weight.original.detach().clone()
    parametrize.remove_parametrizations(layer, "weight", leave_parametrized=leave_parametrized)
    facts["after remove_parametrizations: type"] = type(layer).__name__
    # leave_parametrized=True keeps the constrained value; False puts the raw
    # original tensor back as the weight.
    facts["weight == last constrained value"] = bool(torch.equal(layer.weight, assigned))
    facts["weight == raw original"] = bool(torch.equal(layer.weight, original))
    return {"weight": weight, "original": original, "facts": facts}


@demo("orthogonal, spectral_norm and weight_norm parametrizations")
def builtin_parametrizations(kind: str = "orthogonal", steps: int = 30) -> dict[str, Any]:
    """Train a small layer for a few steps and check the constraint after each.

    `orthogonal` keeps W^T W = I (so the layer preserves norms). `spectral_norm`
    divides W by an estimate of its largest singular value, obtained by power
    iteration that advances one step each time the weight is computed in
    training mode, so the result is close to (not exactly) 1.
    `weight_norm` splits W into a magnitude g and a direction v. These are the
    parametrization-based replacements of the old hook-based
    `torch.nn.utils.weight_norm` / `spectral_norm`.
    """
    torch.manual_seed(0)
    layer = nn.Linear(6, 6)
    if kind == "orthogonal":
        parametrizations.orthogonal(layer)
    elif kind == "spectral_norm":
        parametrizations.spectral_norm(layer)
    else:
        parametrizations.weight_norm(layer)
    optimizer = torch.optim.Adam(layer.parameters(), lr=0.05)
    x, y = torch.randn(64, 6), 3 * torch.randn(64, 6)
    largest, losses = [], []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = F.mse_loss(layer(x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        largest.append(float(torch.linalg.matrix_norm(layer.weight.detach(), ord=2)))
    w = layer.weight.detach()
    facts: dict[str, Any] = {
        "parameters": {n: tuple(p.shape) for n, p in layer.named_parameters()},
        "buffers": [n for n, _ in layer.named_buffers()],
        "singular values of the weight": [round(float(s), 3) for s in torch.linalg.svdvals(w)],
    }
    if kind == "orthogonal":
        facts["W^T W == I"] = bool(torch.allclose(w.T @ w, torch.eye(6), atol=1e-4))
    elif kind == "spectral_norm":
        # The power-iteration estimate lags behind the latest optimizer step, so the
        # norm is close to 1 rather than exactly 1. Eval mode stops the iteration.
        layer.eval()
        facts["largest singular value (eval mode)"] = round(
            float(torch.linalg.matrix_norm(layer.weight.detach(), ord=2)), 4
        )
    else:
        g = layer.parametrizations.weight.original0.detach()
        v = layer.parametrizations.weight.original1.detach()
        # weight = g * v / ||v||, with the norm taken per output row (dim=0 default).
        facts["weight == g * v / ||v|| (per row)"] = bool(
            torch.allclose(w, g * v / v.norm(dim=1, keepdim=True), atol=1e-6)
        )
        facts["g == row norms of the weight"] = bool(
            torch.allclose(g.flatten(), w.norm(dim=1), atol=1e-6)
        )
    return {"largest singular value per step": largest, "loss": losses, "facts": facts}


# ---------------------------------------------------------------------------
# Pruning
# ---------------------------------------------------------------------------


class ThresholdPruning(prune.BasePruningMethod):
    """Custom pruning: remove every weight whose magnitude is below a threshold."""

    PRUNING_TYPE = "unstructured"

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    def compute_mask(self, t: torch.Tensor, default_mask: torch.Tensor) -> torch.Tensor:
        # Combine with the existing mask so that pruned weights stay pruned.
        return default_mask * (t.abs() > self.threshold)


def _masks(amount: float) -> dict[str, Any]:
    """Apply each pruning function to a fresh copy of one layer and collect the masks."""
    torch.manual_seed(0)
    base = nn.Linear(12, 8)
    checker = (torch.arange(8).view(-1, 1) + torch.arange(12)) % 2
    methods: dict[str, Callable[[nn.Module], Any]] = {
        "identity": lambda m: prune.identity(m, "weight"),
        "random_unstructured": lambda m: prune.random_unstructured(m, "weight", amount=amount),
        "l1_unstructured": lambda m: prune.l1_unstructured(m, "weight", amount=amount),
        # Structured: whole rows (dim=0, output neurons) at once.
        "random_structured (rows)": lambda m: prune.random_structured(
            m, "weight", amount=amount, dim=0
        ),
        "ln_structured (n=2, rows)": lambda m: prune.ln_structured(
            m, "weight", amount=amount, n=2, dim=0
        ),
        "ln_structured (n=1, columns)": lambda m: prune.ln_structured(
            m, "weight", amount=amount, n=1, dim=1
        ),
        "custom_from_mask (checkerboard)": lambda m: prune.custom_from_mask(
            m, "weight", mask=checker
        ),
        "ThresholdPruning (|w| > 0.15)": lambda m: ThresholdPruning.apply(
            m, "weight", threshold=0.15
        ),
    }
    masks, kinds = {}, {}
    for name, fn in methods.items():
        layer = copy.deepcopy(base)
        fn(layer)
        masks[name] = layer.weight_mask.clone()
        hook = next(iter(layer._forward_pre_hooks.values()))
        kinds[name] = type(hook).__name__
    return {"masks": masks, "base": base, "method classes": kinds}


@demo("Pruning methods and what they store")
def pruning_methods(amount: float = 0.5) -> dict[str, Any]:
    """Every pruning function on the same Linear(12, 8) weight, and the mechanics behind them.

    Pruning does not shrink anything: it renames the parameter to
    `weight_orig`, adds a buffer `weight_mask`, and installs a forward pre-hook
    that recomputes `weight = weight_orig * weight_mask` before each call.
    `prune.remove` makes it permanent by baking the product into a plain
    parameter. Structured methods remove whole rows or columns, which is what
    can actually be cut out of the matrix to save compute.
    """
    collected = _masks(amount)
    base = copy.deepcopy(collected["base"])
    prune.l1_unstructured(base, "weight", amount=amount)
    names_after = (
        [n for n, _ in base.named_parameters()],
        [n for n, _ in base.named_buffers()],
    )
    product = torch.equal(base.weight, base.weight_orig * base.weight_mask)
    # Pruning twice: the second amount applies to what is still unpruned, and
    # the methods are kept together in a PruningContainer.
    prune.random_unstructured(base, "weight", amount=0.5)
    container = next(iter(base._forward_pre_hooks.values()))
    remaining = float(base.weight_mask.mean())
    pruned_flag = prune.is_pruned(base)
    prune.remove(base, "weight")
    # global_unstructured ranks weights of several layers together.
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(12, 8), nn.Linear(8, 8), nn.Linear(8, 4))
    with torch.no_grad():
        net[1].weight.mul_(10)  # make one layer's weights much larger
    prune.global_unstructured(
        [(m, "weight") for m in net], pruning_method=prune.L1Unstructured, amount=0.5
    )
    return {
        "masks": collected["masks"],
        "facts": {
            "hook class per method": collected["method classes"],
            "parameters / buffers after pruning": names_after,
            "weight == weight_orig * weight_mask": product,
            "after a second prune: hook type": type(container).__name__,
            "is a PruningContainer": isinstance(container, prune.PruningContainer),
            "methods in the container": [type(m).__name__ for m in container._pruning_methods],
            f"fraction kept after {amount} then 0.5": round(remaining, 3),
            "is_pruned before remove": pruned_flag,
            "after remove: parameters": [n for n, _ in base.named_parameters()],
            "is_pruned after remove": prune.is_pruned(base),
            "global_unstructured(0.5): fraction kept per layer": [
                round(float(m.weight_mask.mean()), 3) for m in net
            ],
            # Class-based API, used by global_unstructured and for custom methods.
            "classes": [
                c.__name__
                for c in (
                    prune.Identity,
                    prune.RandomUnstructured,
                    prune.L1Unstructured,
                    prune.RandomStructured,
                    prune.LnStructured,
                    prune.CustomFromMask,
                )
            ],
        },
    }


def _classifier(seed: int) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3)
    )


@demo("Accuracy versus sparsity on a tiny model", slow=True, fast={"steps": 40})
def prune_accuracy(steps: int = 400, seed: int = 0) -> dict[str, Any]:
    """Train a small MLP on spirals, then prune more and more of it three ways.

    Global magnitude pruning ranks all weights together and removes the
    smallest; random pruning removes the same number at random; structured
    pruning removes whole hidden neurons (rows) by L2 norm. Small-magnitude
    weights contribute little, so magnitude pruning keeps accuracy far longer.
    """
    x, y = data.spirals(600, seed=seed)
    model = _classifier(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    with single_thread():
        for _ in training.fit(
            model, nn.CrossEntropyLoss(), optimizer, training.full_batch(x, y), steps=steps
        ):
            pass
    model.eval()
    linears = lambda m: [layer for layer in m if isinstance(layer, nn.Linear)]  # noqa: E731
    levels = [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]
    curves: dict[str, list[float]] = {
        "global L1 (magnitude)": [],
        "random (mean of 5 draws)": [],
        "neurons (L2 rows)": [],
    }
    torch.manual_seed(seed)
    with torch.no_grad():
        for amount in levels:
            magnitude, neurons = copy.deepcopy(model), copy.deepcopy(model)
            prune.global_unstructured(
                [(m, "weight") for m in linears(magnitude)],
                pruning_method=prune.L1Unstructured,
                amount=amount,
            )
            # The output layer keeps its rows: removing one would delete a class.
            for m in linears(neurons)[:-1]:
                prune.ln_structured(m, "weight", amount=amount, n=2, dim=0)
            curves["global L1 (magnitude)"].append(training.accuracy(magnitude(x), y))
            curves["neurons (L2 rows)"].append(training.accuracy(neurons(x), y))
            # Random masks vary a lot from draw to draw; average a few.
            draws = []
            for _ in range(5):
                random = copy.deepcopy(model)
                for m in linears(random):
                    prune.random_unstructured(m, "weight", amount=amount)
                draws.append(training.accuracy(random(x), y))
            curves["random (mean of 5 draws)"].append(sum(draws) / len(draws))
    return {"sparsity": levels, "accuracy": curves, "chance": 1 / 3}


# ---------------------------------------------------------------------------
# Gradients, fusion and other utilities
# ---------------------------------------------------------------------------


@demo("Gradient clipping: by global norm, by value, in two stages")
def gradient_clipping(
    max_norm: float = 1.0, clip_value: float = 0.05, seed: int = 0
) -> dict[str, Any]:
    """Three ways to bound a gradient before the optimizer step.

    `clip_grad_norm_` rescales all gradients together so their global norm is
    at most `max_norm`: the direction is preserved. `clip_grad_value_` clamps
    each element, which changes the direction. `get_total_norm` plus
    `clip_grads_with_norm_` split the first into two steps, so the norm can be
    computed (or all-reduced across ranks) separately from the scaling.
    """
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 4))
    x = torch.randn(32, 8)

    def fresh_grads() -> list[torch.Tensor]:
        model.zero_grad()
        # A large loss scale makes the gradients big enough to be clipped.
        (50 * model(x).pow(2).mean()).backward()
        return [p.grad.clone() for p in model.parameters()]

    names = [n for n, _ in model.named_parameters()]
    original = fresh_grads()
    returned = nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    by_norm = [p.grad.clone() for p in model.parameters()]
    fresh_grads()
    total = nn.utils.get_total_norm([p.grad for p in model.parameters()])
    nn.utils.clip_grads_with_norm_(model.parameters(), max_norm, total)
    two_stage = [p.grad.clone() for p in model.parameters()]
    fresh_grads()
    nn.utils.clip_grad_value_(model.parameters(), clip_value)
    by_value = [p.grad.clone() for p in model.parameters()]
    flat = lambda gs: torch.cat([g.flatten() for g in gs])  # noqa: E731
    cosine = lambda a, b: float(F.cosine_similarity(flat(a), flat(b), dim=0))  # noqa: E731
    fresh_grads()
    inf_norm = nn.utils.clip_grad_norm_(model.parameters(), 1e9, norm_type=float("inf"))
    model[0].weight.grad[0, 0] = float("nan")
    try:
        nn.utils.clip_grad_norm_(model.parameters(), max_norm, error_if_nonfinite=True)
        nonfinite = "no error"
    except RuntimeError as err:
        nonfinite = str(err).splitlines()[0][:110]
    return {
        "norms": {
            name: {
                "original": float(o.norm()),
                "clip_grad_norm_": float(n.norm()),
                "clip_grad_value_": float(v.norm()),
            }
            for name, o, n, v in zip(names, original, by_norm, by_value, strict=True)
        },
        "facts": {
            "global norm before (returned by clip_grad_norm_)": round(float(returned), 4),
            "== get_total_norm": bool(torch.isclose(returned, total)),
            "global norm after clip_grad_norm_": round(float(flat(by_norm).norm()), 4),
            "two-stage result == clip_grad_norm_": all(
                torch.allclose(a, b) for a, b in zip(by_norm, two_stage, strict=True)
            ),
            "direction kept by norm clipping (cosine)": round(cosine(original, by_norm), 6),
            "direction kept by value clipping (cosine)": round(cosine(original, by_value), 4),
            "largest |element| after clip_grad_value_": round(float(flat(by_value).abs().max()), 4),
            "norm_type=inf returns the largest |element|": bool(
                torch.isclose(inf_norm, flat(original).abs().max())
            ),
            "error_if_nonfinite=True with a NaN gradient": nonfinite,
        },
    }


@demo("Fusing batch norm into the preceding conv or linear layer")
def bn_fusion(seed: int = 0) -> dict[str, Any]:
    """In eval mode a BatchNorm is a fixed per-channel affine map, so it can be
    folded into the weights and bias of the layer before it.

    The fused layer computes the same output with one op instead of two. It is
    only valid in eval mode, where batch norm uses its running statistics;
    in training mode it normalizes with the batch's own statistics.
    """
    torch.manual_seed(seed)
    # A conv without bias, as usual before batch norm (the norm's beta replaces it).
    conv, bn = nn.Conv2d(3, 8, 3, bias=False), nn.BatchNorm2d(8)
    linear, bn1d = nn.Linear(6, 5), nn.BatchNorm1d(5)
    # Non-trivial running statistics and affine parameters, as after training.
    with torch.no_grad():
        for norm in (bn, bn1d):
            norm.running_mean.uniform_(-1, 1)
            norm.running_var.uniform_(0.5, 2)
            norm.weight.uniform_(0.5, 1.5)
            norm.bias.uniform_(-0.5, 0.5)
    for module in (conv, bn, linear, bn1d):
        module.eval()
    image, features = torch.randn(2, 3, 7, 7), torch.randn(4, 6)
    with torch.no_grad():
        fused_conv = nn.utils.fuse_conv_bn_eval(conv, bn)
        fused_linear = nn.utils.fuse_linear_bn_eval(linear, bn1d)
        w, b = nn.utils.fuse_conv_bn_weights(
            conv.weight, conv.bias, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias
        )
        lw, lb = nn.utils.fuse_linear_bn_weights(
            linear.weight,
            linear.bias,
            bn1d.running_mean,
            bn1d.running_var,
            bn1d.eps,
            bn1d.weight,
            bn1d.bias,
        )
        conv_equal = torch.allclose(fused_conv(image), bn(conv(image)), atol=1e-5)
        linear_equal = torch.allclose(fused_linear(features), bn1d(linear(features)), atol=1e-5)
        weights_equal = torch.allclose(F.conv2d(image, w, b), fused_conv(image), atol=1e-6)
        linear_weights_equal = torch.allclose(F.linear(features, lw, lb), fused_linear(features))
    conv.train()
    try:
        nn.utils.fuse_conv_bn_eval(conv, bn)
        training_mode = "allowed"
    except AssertionError as err:
        training_mode = f"AssertionError: {err}"
    # Per channel: scale = gamma / sqrt(var + eps); w' = w * scale; b' = (b - mean) * scale + beta.
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return {
        "conv + bn == fused conv": conv_equal,
        "linear + bn == fused linear": linear_equal,
        "fuse_conv_bn_weights gives the same conv": weights_equal,
        "fuse_linear_bn_weights gives the same linear": linear_weights_equal,
        "fused weight == w * gamma / sqrt(var + eps)": bool(
            torch.allclose(w, conv.weight * scale.view(-1, 1, 1, 1), atol=1e-6)
        )
        and bool(
            # With no conv bias, b' = beta - mean * scale.
            torch.allclose(b, bn.bias - bn.running_mean * scale, atol=1e-6)
        ),
        "modules before / after": (2, 1),
        "conv had a bias / fused conv has a bias": (
            conv.bias is not None,
            fused_conv.bias is not None,
        ),
        "fusing a module in training mode": training_mode,
    }


@demo("parameters_to_vector, functional_call, memory format, Flatten and Unflatten")
def parameter_utilities(seed: int = 0) -> dict[str, Any]:
    """Small helpers that come up around models.

    A flat parameter vector is what classical optimizers and some
    second-order methods want. `torch.func.functional_call` runs a module with
    substitute parameters without modifying it (the older
    `torch.nn.utils.stateless.functional_call` is deprecated in its favor).
    The memory-format converters re-lay conv weights for channels-last
    execution, and Flatten / Unflatten are the reshape layers for Sequential.
    """
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))
    vec = nn.utils.parameters_to_vector(model.parameters())
    x = torch.randn(5, 4)
    model(x).sum().backward()
    grads = nn.utils.parameters_to_vector(p.grad for p in model.parameters())
    # One plain gradient-descent step done on the flat vector, then written back.
    nn.utils.vector_to_parameters(vec - 0.1 * grads, model.parameters())
    after = nn.utils.parameters_to_vector(model.parameters())

    zeros = {name: torch.zeros_like(p) for name, p in model.named_parameters()}
    substituted = torch.func.functional_call(model, zeros, (x,))

    convs = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Conv2d(8, 8, 3))
    before_strides = convs[0].weight.stride()
    nn.utils.convert_conv2d_weight_memory_format(convs, torch.channels_last)
    conv3d = nn.Sequential(nn.Conv3d(2, 4, 3))
    nn.utils.convert_conv3d_weight_memory_format(conv3d, torch.channels_last_3d)

    images = torch.randn(2, 3, 4, 5)
    flat = nn.Flatten()(images)
    restored = nn.Unflatten(1, (3, 4, 5))(flat)
    stateless_doc = inspect.getdoc(nn.utils.stateless.functional_call) or ""
    return {
        "number of parameters == vector length": (
            sum(p.numel() for p in model.parameters()),
            len(vec),
        ),
        "vector_to_parameters applied the step": bool(torch.allclose(after, vec - 0.1 * grads)),
        "functional_call with zero params: output": substituted.tolist()[0],
        "... model's own weights untouched": bool(
            torch.equal(nn.utils.parameters_to_vector(model.parameters()), after)
        ),
        "stateless.functional_call deprecated": "deprecated" in stateless_doc,
        "conv weight strides before": before_strides,
        "conv weight strides after channels_last": convs[0].weight.stride(),
        "both convs converted": all(
            c.weight.is_contiguous(memory_format=torch.channels_last) for c in (convs[0], convs[2])
        ),
        "conv3d weight is channels_last_3d": conv3d[0].weight.is_contiguous(
            memory_format=torch.channels_last_3d
        ),
        "Flatten() (start_dim=1): (2, 3, 4, 5) ->": tuple(flat.shape),
        "Flatten(0, 1): ->": tuple(nn.Flatten(0, 1)(images).shape),
        "Unflatten(1, (3, 4, 5)) restores": bool(torch.equal(restored, images)),
    }
