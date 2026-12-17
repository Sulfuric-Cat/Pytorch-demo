"""torchao/01 · Post-training quantization with `quantize_`.

Quantization stores weights (and sometimes activations) in fewer bits: int8,
int4, float8. torchao does it with one call, `quantize_(model, config)`, which
swaps each Linear weight for a tensor subclass that holds the small integers
plus their scales and knows how to multiply with them. The config decides the
bit width, the granularity of the scales, and which kernels may run. This topic
applies every config that works on a CPU to a small trained classifier and
measures what changes: size, accuracy, speed.

Docs: https://docs.pytorch.org/ao/stable/api_reference/api_ref_quantization.html
      https://docs.pytorch.org/ao/stable/api_reference/api_ref_utils.html
      https://docs.pytorch.org/ao/stable/eager_tutorials/first_quantization_example.html
"""

from __future__ import annotations

import contextlib
import functools
import io
import logging
import time
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import nn

from torch_tour import data
from torch_tour.env import Unavailable, optional_import
from torch_tour.registry import Api, Topic, demo


@contextlib.contextmanager
def _quiet_loggers(*names: str) -> Iterator[None]:
    """Raise some loggers to ERROR for the duration of a block, then restore them."""
    loggers = [logging.getLogger(name) for name in names]
    levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        for logger, level in zip(loggers, levels, strict=True):
            logger.setLevel(level)


def import_quietly(name: str) -> Any:
    """`optional_import` without torchao's import-time log lines.

    On import, torchao tries to load its CUDA-only extensions (MX and CUTLASS
    kernels) and logs a warning for each one a CPU machine cannot load, and
    torch warns about an enum torchao registers with torch.compile. Neither is
    an error. Only these two loggers are touched, and only during the import.
    """
    with _quiet_loggers("torchao", "torch.utils._pytree"):
        return optional_import(name)


torchao = import_quietly("torchao")
aoq = import_quietly("torchao.quantization")
common = import_quietly("torchao.quantization.quantize_.common")
workflows = import_quietly("torchao.quantization.quantize_.workflows")
aocore = import_quietly("torchao.core.config")
aoutils = import_quietly("torchao.utils")

_REF = "https://docs.pytorch.org/ao/stable/api_reference"
_QUANT = f"{_REF}/api_ref_quantization.html"
_UTILS = f"{_REF}/api_ref_utils.html"

TOPIC = Topic(
    id="torchao/01",
    title="Post-training quantization with `quantize_`",
    summary=(
        "quantize_ with every workflow config that runs on a CPU, what the quantized tensor "
        "subclasses store, scale granularity, per-layer choices with FqnToConfig, kernel and "
        "packing options, and float versus quantized size, accuracy and latency on a trained "
        "classifier. Configs that need a GPU are applied where possible and their real "
        "requirement is shown."
    ),
    requires=("lib:torchao",),
    apis=(
        Api("torchao.quantization.quantize_"),
        Api("torchao.quantization.FqnToConfig"),
        Api("torchao.quantization.Int8WeightOnlyConfig"),
        Api("torchao.quantization.Int8DynamicActivationInt8WeightConfig"),
        Api("torchao.quantization.Int4WeightOnlyConfig"),
        Api("torchao.quantization.IntxWeightOnlyConfig"),
        Api("torchao.quantization.Int8DynamicActivationIntxWeightConfig"),
        Api("torchao.quantization.Float8WeightOnlyConfig"),
        Api("torchao.quantization.Float8DynamicActivationFloat8WeightConfig"),
        Api("torchao.quantization.Float8DynamicActivationInt4WeightConfig"),
        Api("torchao.quantization.quantize_.common.KernelPreference"),
        Api("torchao.quantization.quantize_.common.KernelPreference.AUTO"),
        Api("torchao.quantization.quantize_.common.KernelPreference.TORCH"),
        Api("torchao.quantization.quantize_.common.KernelPreference.MSLK"),
        Api("torchao.quantization.quantize_.common.KernelPreference.EMULATED"),
        Api("torchao.quantization.quantize_.common.PackingFormat"),
        Api("torchao.quantization.quantize_.common.PackingFormat.PLAIN"),
        Api("torchao.quantization.quantize_.common.QuantizeTensorKwargs"),
        Api("torchao.core.config.AOBaseConfig"),
        Api("torchao.utils.TorchAOBaseTensor"),
        Api("torchao.quantization.PerTensor", url=_QUANT),
        Api("torchao.quantization.PerAxis", url=_QUANT),
        Api("torchao.quantization.PerGroup", url=_QUANT),
        Api("torchao.quantization.PerRow", url=_QUANT),
        Api("torchao.quantization.PerToken", url=_QUANT),
        Api("torchao.quantization.PerBlock", url=_QUANT),
        Api("torchao.quantization.Int8Tensor", url=_QUANT),
        Api("torchao.quantization.IntxUnpackedToInt8Tensor", url=_QUANT),
        Api("torchao.quantization.Float8Tensor", url=_QUANT),
    ),
    docs=(
        _QUANT,
        _UTILS,
        "https://docs.pytorch.org/ao/stable/eager_tutorials/first_quantization_example.html",
        "https://docs.pytorch.org/ao/stable/eager_tutorials/serialization.html",
        "https://docs.pytorch.org/ao/stable/contributing/quantization_overview.html",
    ),
)


# ---------------------------------------------------------------------------
# A small trained classifier, shared by the demos (and by torchao/02, /03 and
# executorch/04). Training takes about half a second, so it runs once per process.
# ---------------------------------------------------------------------------


class DigitNet(nn.Module):
    """A three-layer MLP for 16×16 seven-segment digits: 256 → 256 → 256 → 10."""

    def __init__(self, hidden: int = 256) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(256, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.fc1(self.flatten(x)))
        return self.head(torch.relu(self.fc2(h)))


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """Run a block with one intra-op thread, then restore the previous count.

    Matmuls as small as this classifier's gain nothing from several threads,
    and on a busy machine the threads spend their time waiting for each other.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@functools.cache
def _trained_state(steps: int = 300) -> dict[str, torch.Tensor]:
    """Train DigitNet once and keep its weights (the cache is per process)."""
    x, y = data.segment_digits(n=2048, seed=0)
    generator = torch.Generator().manual_seed(0)
    # fork_rng: the layer initialisation uses the global RNG, which a demo
    # must not leave changed.
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = DigitNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    with single_thread():
        for _ in range(steps):
            idx = torch.randint(0, len(x), (128,), generator=generator)
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def trained_classifier() -> DigitNet:
    """A fresh copy of the trained classifier, in eval mode."""
    model = DigitNet()
    model.load_state_dict(_trained_state())
    return model.eval()


@functools.cache
def _test_set() -> tuple[torch.Tensor, torch.Tensor]:
    return data.segment_digits(n=1024, seed=1)


def test_set() -> tuple[torch.Tensor, torch.Tensor]:
    """Held-out digits (a different seed from the training set)."""
    return _test_set()


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    return float((model(x).argmax(-1) == y).float().mean())


def state_dict_bytes(model: nn.Module) -> int:
    """Bytes of `torch.save(model.state_dict())`: what a checkpoint costs on disk."""
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return len(buffer.getvalue())


@torch.no_grad()
def median_ms(fn: Callable[[], Any], repeats: int = 20, warmup: int = 3) -> float:
    """Median wall time of `fn()` in milliseconds.

    The median ignores the occasional slow run caused by other processes,
    which a mean would not. Timings are reported, never asserted on.
    """
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    times.sort()
    return times[len(times) // 2] * 1e3


def sqnr_db(reference: torch.Tensor, approx: torch.Tensor) -> float:
    """Signal-to-quantization-noise ratio in dB: higher is closer.

    Each extra bit of an ideal uniform quantizer adds about 6 dB.
    """
    noise = (reference - approx).float().norm()
    if float(noise) == 0.0:
        return float("inf")
    return float(20 * torch.log10(reference.float().norm() / noise))


def _first_line(err: BaseException, width: int = 160) -> str:
    text = str(err).strip().splitlines()
    return f"{type(err).__name__}: {text[0][:width] if text else ''}"


def _stores(weight: torch.Tensor) -> str:
    """What a quantized weight holds, e.g. 'qdata int8 256×256, scale float32 256×1'."""
    names = list(getattr(weight, "tensor_data_names", []))
    names += list(getattr(weight, "optional_tensor_data_names", None) or [])
    parts = []
    for name in names:
        value = getattr(weight, name, None)
        if isinstance(value, torch.Tensor):
            shape = "×".join(str(d) for d in value.shape) or "scalar"
            parts.append(f"{name} {str(value.dtype).replace('torch.', '')} {shape}")
    return ", ".join(parts) if parts else f"{str(weight.dtype).replace('torch.', '')} (float)"


def cpu_configs() -> dict[str, Any]:
    """The configs of the gallery, by display name. Built on call: needs torchao."""
    return {
        "Int8WeightOnlyConfig": aoq.Int8WeightOnlyConfig(),
        "Int8DynamicActivationInt8WeightConfig": aoq.Int8DynamicActivationInt8WeightConfig(),
        "IntxWeightOnlyConfig (int8, per axis)": aoq.IntxWeightOnlyConfig(),
        "IntxWeightOnlyConfig (int4, group 32)": aoq.IntxWeightOnlyConfig(
            weight_dtype=torch.int4, granularity=aoq.PerGroup(32)
        ),
        "Int8DynamicActivationIntxWeightConfig (int4)": aoq.Int8DynamicActivationIntxWeightConfig(
            weight_dtype=torch.int4, weight_granularity=aoq.PerGroup(32)
        ),
        "Float8WeightOnlyConfig": aoq.Float8WeightOnlyConfig(),
        "Float8DynamicActivationFloat8WeightConfig": (
            aoq.Float8DynamicActivationFloat8WeightConfig()
        ),
        "Int4WeightOnlyConfig": aoq.Int4WeightOnlyConfig(group_size=32),
        "Float8DynamicActivationInt4WeightConfig": aoq.Float8DynamicActivationInt4WeightConfig(),
    }


# Exceptions torchao raises when a config cannot run on this hardware: an
# assertion about the GPU, a missing kernel package, an unsupported device.
_HARDWARE_ERRORS = (AssertionError, ImportError, NotImplementedError, RuntimeError, ValueError)


@demo(
    "Every config on a trained classifier: size, accuracy, latency", slow=True, fast={"repeats": 3}
)
def config_gallery(repeats: int = 20) -> list[dict[str, Any]]:
    """Apply each workflow config to a copy of the classifier and measure it.

    Configs whose kernels need a GPU (or a package this machine lacks) are
    attempted too: the row then shows the real reason instead of numbers.
    """
    x, y = test_set()
    reference = trained_classifier()
    with torch.no_grad():
        ref_logits = reference(x)
    rows = [
        {
            "config": "float32 (no quantization)",
            "status": "ok",
            "weight type": "Parameter",
            "fc1.weight stores": _stores(reference.fc1.weight),
            "size kB": state_dict_bytes(reference) / 1e3,
            "accuracy": accuracy(reference, x, y),
            "SQNR dB": float("inf"),
            "CPU ms": median_ms(lambda: reference(x), repeats),
        }
    ]
    for name, config in cpu_configs().items():
        model = trained_classifier()
        try:
            # quantize_ works in place: it walks the modules and replaces each
            # Linear's weight Parameter with a quantized tensor subclass.
            aoq.quantize_(model, config)
            with torch.no_grad():
                logits = model(x)
        except _HARDWARE_ERRORS as err:
            rows.append({"config": name, "status": "unavailable here: " + _first_line(err)})
            continue
        rows.append(
            {
                "config": name,
                "status": "ok",
                "weight type": type(model.fc1.weight).__name__,
                "fc1.weight stores": _stores(model.fc1.weight),
                "size kB": state_dict_bytes(model) / 1e3,
                "accuracy": float((logits.argmax(-1) == y).float().mean()),
                "SQNR dB": sqnr_db(ref_logits, logits),
                # Reported only: on a CPU most of these configs dequantize and
                # run a float matmul, so they are often slower than float32.
                "CPU ms": median_ms(lambda m=model: m(x), repeats),
            }
        )
    return rows


# Configs whose weights can be shown in the next demo; all of them run on a CPU.
INSPECTABLE = (
    "Int8WeightOnlyConfig",
    "Int8DynamicActivationInt8WeightConfig",
    "IntxWeightOnlyConfig (int4, group 32)",
    "Float8WeightOnlyConfig",
)


@demo("Inside a quantized weight")
def inside_a_quantized_weight(
    config_name: str = "Int8WeightOnlyConfig", rows: int = 8, cols: int = 64
) -> dict[str, Any]:
    """Quantize one Linear and open up the tensor subclass that replaces its weight."""
    if config_name not in INSPECTABLE:
        raise ValueError(f"choose one of {INSPECTABLE}")
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    layer = nn.Linear(cols, rows)
    with torch.no_grad():
        layer.weight.copy_(torch.randn(rows, cols, generator=generator) * 0.1)
    original = layer.weight.detach().clone()
    config = cpu_configs()[config_name]
    holder = nn.Sequential(layer)
    aoq.quantize_(holder, config)
    weight = holder[0].weight
    data_names = list(weight.tensor_data_names) + list(
        getattr(weight, "optional_tensor_data_names", None) or []
    )
    attribute_names = list(weight.tensor_attribute_names) + list(
        getattr(weight, "optional_tensor_attribute_names", None) or []
    )
    parts = {
        name: getattr(weight, name)
        for name in data_names
        if isinstance(getattr(weight, name, None), torch.Tensor)
    }
    dequantized = weight.dequantize()
    stored = sum(t.numel() * t.element_size() for t in parts.values())
    act_kwargs = getattr(weight, "act_quant_kwargs", None)
    return {
        "original": original,
        # Integer and float8 codes are shown as float so they can be drawn.
        "parts": {name: t.float() for name, t in parts.items()},
        "dequantized": dequantized.detach(),
        "error": (dequantized - original).detach(),
        "facts": {
            "isinstance(config, AOBaseConfig)": isinstance(config, aocore.AOBaseConfig),
            "type(weight)": type(weight).__name__,
            # Each config family has its own subclass: Int8Tensor for the int8
            # configs, IntxUnpackedToInt8Tensor for 1 to 8 bits, Float8Tensor.
            "is one of": [
                cls.__name__
                for cls in (aoq.Int8Tensor, aoq.IntxUnpackedToInt8Tensor, aoq.Float8Tensor)
                if isinstance(weight, cls)
            ],
            "isinstance(weight, TorchAOBaseTensor)": isinstance(weight, aoutils.TorchAOBaseTensor),
            # The subclass still claims the float dtype and shape, so code that
            # inspects weight.dtype or weight.shape keeps working.
            "weight.dtype, weight.shape": f"{weight.dtype}, {tuple(weight.shape)}",
            "tensor_data_names": data_names,
            "attributes": {name: str(getattr(weight, name, None)) for name in attribute_names},
            "bytes stored / bytes as float32": f"{stored} / {original.numel() * 4}",
            # Dynamic-activation configs keep the recipe for quantizing the
            # input on the weight itself, in a QuantizeTensorKwargs container.
            "activation recipe (act_quant_kwargs)": str(act_kwargs),
            "act_quant_kwargs is a QuantizeTensorKwargs": isinstance(
                act_kwargs, common.QuantizeTensorKwargs
            ),
            "max |dequantized - original|": float((dequantized - original).abs().max()),
            "SQNR dB": sqnr_db(original, dequantized),
        },
    }


def _outlier_weight(rows: int = 16, cols: int = 64) -> torch.Tensor:
    """Small Gaussian weights with one loud row and one loud block of columns.

    Real layers look like this: a few channels carry much larger values, and a
    single scale for the whole tensor wastes its levels on them.
    """
    generator = torch.Generator().manual_seed(1)
    weight = torch.randn(rows, cols, generator=generator) * 0.05
    weight[3] *= 12.0
    weight[:, 40:48] *= 6.0
    return weight


@demo("Granularity: how many scales, and where")
def granularity(bits: int = 4, group_size: int = 16) -> dict[str, Any]:
    """Quantize one weight with different scale granularities and compare the errors.

    PerTensor uses one scale, PerRow / PerAxis(0) one per output channel,
    PerGroup one per run of `group_size` input values. More scales cost a
    little memory and buy accuracy, most of all when values are uneven.
    """
    torch.manual_seed(0)
    weight = _outlier_weight()
    intx = getattr(torch, f"int{bits}")
    candidates = {
        "Int8WeightOnly · PerTensor": aoq.Int8WeightOnlyConfig(granularity=aoq.PerTensor()),
        "Int8WeightOnly · PerRow": aoq.Int8WeightOnlyConfig(granularity=aoq.PerRow()),
        f"Int8WeightOnly · PerGroup({group_size})": aoq.Int8WeightOnlyConfig(
            granularity=aoq.PerGroup(group_size)
        ),
        f"Intx int{bits} · PerAxis(0)": aoq.IntxWeightOnlyConfig(
            weight_dtype=intx, granularity=aoq.PerAxis(0)
        ),
        f"Intx int{bits} · PerGroup({group_size})": aoq.IntxWeightOnlyConfig(
            weight_dtype=intx, granularity=aoq.PerGroup(group_size)
        ),
    }
    results = {}
    for name, config in candidates.items():
        layer = nn.Sequential(nn.Linear(weight.shape[1], weight.shape[0], bias=False))
        with torch.no_grad():
            layer[0].weight.copy_(weight)
        aoq.quantize_(layer, config)
        q = layer[0].weight
        deq = q.dequantize().detach()
        results[name] = {
            "scales": int(q.scale.numel()),
            "scale shape": tuple(q.scale.shape),
            "block_size": tuple(q.block_size),
            "SQNR dB": sqnr_db(weight, deq),
            "error": (deq - weight).abs(),
        }

    # Not every config accepts every granularity; each checks and says which it
    # supports. Trying them all gives the table below instead of a doc search.
    granularities = {
        "PerTensor()": aoq.PerTensor(),
        "PerRow()": aoq.PerRow(),
        "PerAxis(0)": aoq.PerAxis(0),
        f"PerGroup({group_size})": aoq.PerGroup(group_size),
        "PerToken()": aoq.PerToken(),
        "PerBlock((8, 16))": aoq.PerBlock((8, 16)),
    }
    builders = {
        "Int8WeightOnly": lambda g: aoq.Int8WeightOnlyConfig(granularity=g),
        "Int8DynamicActivationInt8Weight": lambda g: aoq.Int8DynamicActivationInt8WeightConfig(
            granularity=g
        ),
        "IntxWeightOnly": lambda g: aoq.IntxWeightOnlyConfig(weight_dtype=intx, granularity=g),
        "Float8WeightOnly": lambda g: aoq.Float8WeightOnlyConfig(granularity=g),
    }
    accepted: dict[str, dict[str, str]] = {}
    for gname, g in granularities.items():
        accepted[gname] = {}
        for cname, build in builders.items():
            layer = nn.Sequential(nn.Linear(64, 16))
            try:
                aoq.quantize_(layer, build(g))
                accepted[gname][cname] = "accepted"
            except (AssertionError, ValueError):
                accepted[gname][cname] = "rejected"
    return {"weight": weight, "results": results, "accepted": accepted}


class _Tagger(nn.Module):
    """Embedding plus five Linears with distinct names, to address them by FQN."""

    def __init__(self, vocab: int = 100, dim: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.enc1 = nn.Linear(dim, dim)
        self.enc2 = nn.Linear(dim, dim)
        self.dec1 = nn.Linear(dim, dim)
        self.dec2 = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.emb(tokens).mean(1)
        for layer in (self.enc1, self.enc2, self.dec1, self.dec2):
            h = torch.relu(layer(h))
        return self.head(h)


def _describe_weights(model: nn.Module) -> list[dict[str, Any]]:
    rows = []
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.Tensor):
            continue
        target = getattr(weight, "target_dtype", None)
        act = getattr(weight, "act_quant_kwargs", None) or getattr(
            weight, "activation_quantization", None
        )
        rows.append(
            {
                "module": name,
                "type": type(module).__name__,
                "weight": type(weight).__name__,
                "stores": _stores(weight),
                "target dtype": str(target).replace("torch.", "") if target else "",
                "activations quantized": "yes" if act else "no",
            }
        )
    return rows


@demo("Per-layer choices: FqnToConfig and filter_fn")
def per_layer_choices() -> dict[str, Any]:
    """Give different layers different configs, by name, by regex, or by a filter."""
    torch.manual_seed(0)
    model = _Tagger()
    tokens = torch.randint(0, 100, (4, 7))
    before = model(tokens)
    # Keys are matched with this precedence: exact parameter name, exact module
    # name, parameter regex, module regex ("re:" prefix, full match, first wins).
    # A value of None means "leave this one alone".
    rules = {
        "enc1": aoq.Int8WeightOnlyConfig(),
        "dec2.weight": None,
        r"re:dec\d": aoq.IntxWeightOnlyConfig(
            weight_dtype=torch.int4, granularity=aoq.PerGroup(32)
        ),
        # Embeddings have weights too. Naming the parameter reaches them; the
        # default filter of quantize_ only looks at Linear modules.
        "emb.weight": aoq.IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=aoq.PerAxis(0)),
        "head": aoq.Int8DynamicActivationInt8WeightConfig(),
    }
    # FqnToConfig selects modules itself, so quantize_ needs filter_fn=None.
    aoq.quantize_(model, aoq.FqnToConfig(rules), filter_fn=None)
    after = model(tokens)

    # The other way to choose layers: one config plus a filter function that
    # receives (module, fully qualified name).
    second = _Tagger()
    aoq.quantize_(
        second,
        aoq.IntxWeightOnlyConfig(weight_dtype=torch.int8),
        filter_fn=lambda module, fqn: isinstance(module, nn.Linear) and fqn.startswith("enc"),
    )

    # A wrong combination is reported by torchao, not silently ignored.
    try:
        aoq.quantize_(_Tagger(), aoq.FqnToConfig({"enc1": aoq.Int8WeightOnlyConfig()}))
        clash = "accepted"
    except ValueError as err:
        clash = _first_line(err)
    return {
        "rules": {key: type(value).__name__ if value else "None" for key, value in rules.items()},
        "FqnToConfig result": _describe_weights(model),
        "filter_fn result": _describe_weights(second),
        "SQNR of the logits, dB": sqnr_db(before.detach(), after.detach()),
        "FqnToConfig with the default filter_fn": clash,
    }


@demo("Kernel preference and packing formats")
def kernels_and_packing() -> dict[str, Any]:
    """The knobs that pick a kernel or a memory layout, and which ones run here.

    The same numbers (int4 weights, say) can be laid out for different kernels:
    plain, pre-shuffled for a CUTLASS kernel, tiled for tinygemm. The layout is
    the packing format; KernelPreference says which family of kernels to use.
    """
    # Descriptions from the 0.17 API reference; the installed 0.18 has one
    # member more (TRITON), which the loop below lists as well.
    descriptions = {
        "AUTO": "torchao picks the fastest kernel available for the hardware",
        "TORCH": "kernels that ship with torch, such as torch._scaled_mm",
        "MSLK": "kernels from the MSLK package (CUDA)",
        "EMULATED": "plain dequantize-then-matmul in high precision, for checking numerics",
    }
    preferences = [
        {
            "KernelPreference": member.name,
            "value": member.value,
            "meaning": descriptions.get(member.name, "not in the 0.17 docs"),
        }
        for member in common.KernelPreference
    ]
    documented = [common.KernelPreference.AUTO, common.KernelPreference.TORCH]
    documented += [common.KernelPreference.MSLK, common.KernelPreference.EMULATED]
    packing = [member.name for member in common.PackingFormat]

    torch.manual_seed(0)
    x = torch.randn(4, 64)

    def attempt(config: Any) -> str:
        layer = nn.Sequential(nn.Linear(64, 64))
        try:
            aoq.quantize_(layer, config)
            layer(x)
            return f"runs: {type(layer[0].weight).__name__}"
        except _HARDWARE_ERRORS as err:
            return _first_line(err, 110)

    int4 = [
        {
            "Int4WeightOnlyConfig int4_packing_format": fmt.value,
            "on this machine": attempt(
                aoq.Int4WeightOnlyConfig(group_size=32, int4_packing_format=fmt)
            ),
        }
        for fmt in workflows.Int4PackingFormat
    ]
    intx = [
        {
            "Int8DynamicActivationIntxWeightConfig intx_packing_format": fmt.value,
            "on this machine": attempt(
                aoq.Int8DynamicActivationIntxWeightConfig(
                    weight_dtype=torch.int4, intx_packing_format=fmt
                )
            ),
        }
        for fmt in workflows.IntxPackingFormat
    ]
    float8 = [
        {
            "Float8DynamicActivationFloat8WeightConfig kernel_preference": kp.name,
            "on this machine": attempt(
                aoq.Float8DynamicActivationFloat8WeightConfig(kernel_preference=kp)
            ),
        }
        for kp in documented
    ]
    plain = common.PackingFormat.PLAIN
    return {
        "KernelPreference": preferences,
        "PackingFormat members": packing,
        "PackingFormat.PLAIN": f"{plain.name} = {plain.value!r}",
        "int4 packing formats": int4,
        "intx packing formats": intx,
        "float8 kernel preferences": float8,
    }


@demo(
    "torch.compile on a quantized model",
    slow=True,
    requires=("inductor",),
    fast={"repeats": 3},
)
def compiled_quantized(
    config_name: str = "Int8DynamicActivationInt8WeightConfig", repeats: int = 20
) -> dict[str, Any]:
    """Eager versus compiled latency of the float and the quantized classifier.

    The quantized tensor subclasses are traceable, so torch.compile can fuse the
    quantize, int8 matmul and rescale steps that run one by one in eager mode.
    """
    if config_name not in cpu_configs():
        raise ValueError(f"choose one of {list(cpu_configs())}")
    x, y = test_set()
    float_model = trained_classifier()
    quantized = trained_classifier()
    try:
        aoq.quantize_(quantized, cpu_configs()[config_name])
        quantized(x[:2])
    except _HARDWARE_ERRORS as err:
        raise Unavailable(f"{config_name} does not run here: {_first_line(err)}") from err
    timings: dict[str, dict[str, float]] = {}
    outputs_match = {}
    try:
        for label, model in (("float32", float_model), (config_name, quantized)):
            # Several quantized subclasses warn that they lack a stable hash
            # for the compile cache; that only costs a recompile next time.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                compiled = torch.compile(model)
                with torch.no_grad():
                    start = time.perf_counter()
                    compiled_out = compiled(x)
                    first_call = time.perf_counter() - start
                    eager_out = model(x)
                timings[label] = {
                    "eager ms": median_ms(lambda m=model: m(x), repeats),
                    "compiled ms": median_ms(lambda c=compiled: c(x), repeats),
                    "first compiled call s": first_call,
                }
            outputs_match[label] = bool(
                torch.allclose(compiled_out, eager_out, atol=1e-3, rtol=1e-3)
            )
    finally:
        torch.compiler.reset()
    return {
        "timings": timings,
        "compiled equals eager (atol 1e-3)": outputs_match,
        "accuracy, quantized": accuracy(quantized, x, y),
    }


# Shared with torchao/02, torchao/03 and executorch/04, which reuse the classifier.
__all__ = [
    "DigitNet",
    "accuracy",
    "import_quietly",
    "median_ms",
    "single_thread",
    "sqnr_db",
    "state_dict_bytes",
    "test_set",
    "trained_classifier",
]
