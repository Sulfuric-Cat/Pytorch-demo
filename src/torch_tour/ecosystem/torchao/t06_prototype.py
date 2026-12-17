"""torchao/06 · Prototype features.

torchao keeps new work under `torchao.prototype` until its API settles. The
documented prototypes are the microscaling formats (MX and NVFP4, where every
block of 16 or 32 values shares one scale), a logger that records weight and
activation statistics to decide what to quantize, low-precision attention for
Hopper GPUs, and unsigned sub-byte weights. Everything here may change between
releases; what runs on a CPU runs, the rest says what it needs.

Docs: https://docs.pytorch.org/ao/stable/api_reference/api_ref_quantization.html
      https://docs.pytorch.org/ao/stable/api_reference/api_ref_prototype_quant_logger.html
      https://docs.pytorch.org/ao/stable/api_reference/api_ref_prototype_attention.html
"""

from __future__ import annotations

import copy
import csv
import dataclasses
import inspect
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import nn

from torch_tour.ecosystem.torchao.t01_quantize import import_quietly, sqnr_db, state_dict_bytes
from torch_tour.env import Unavailable, require
from torch_tour.registry import Api, Topic, demo

aoq = import_quietly("torchao.quantization")
common = import_quietly("torchao.quantization.quantize_.common")
mx = import_quietly("torchao.prototype.mx_formats")
quant_logger = import_quietly("torchao.prototype.quant_logger")
quant_logger_impl = import_quietly("torchao.prototype.quant_logger.quant_logger")
attention = import_quietly("torchao.prototype.attention")
fa3 = import_quietly("torchao.prototype.attention.fp8_fa3.attention")
proto_quant = import_quietly("torchao.prototype.quantization")

_REF = "https://docs.pytorch.org/ao/stable/api_reference"
_P = "prototype"

TOPIC = Topic(
    id="torchao/06",
    title="Prototype features",
    summary=(
        "Prototype APIs from the torchao reference: MX and NVFP4 microscaling configs (run on "
        "a CPU through emulation where possible), the quant_logger for weight and activation "
        "statistics, FP8 low-precision attention (Hopper GPUs only) and the UIntx configs "
        "(need the gemlite GPU library)."
    ),
    requires=("lib:torchao",),
    apis=(
        Api("torchao.prototype.mx_formats.MXDynamicActivationMXWeightConfig", stability=_P),
        Api("torchao.prototype.mx_formats.NVFP4WeightOnlyConfig", stability=_P),
        Api("torchao.prototype.mx_formats.NVFP4DynamicActivationNVFP4WeightConfig", stability=_P),
        Api("torchao.prototype.quant_logger.add_activation_loggers", stability=_P),
        Api("torchao.prototype.quant_logger.log_parameter_info", stability=_P),
        Api("torchao.prototype.quant_logger.enable_log_stats_to_file", stability=_P),
        Api("torchao.prototype.quant_logger.enable_log_tensor_save_tensors_to_disk", stability=_P),
        Api("torchao.prototype.quant_logger.reset_counter", stability=_P),
        Api("torchao.prototype.quant_logger.log_tensor", stability=_P),
        Api("torchao.prototype.attention.apply_low_precision_attention", stability=_P),
        Api("torchao.prototype.attention.AttentionBackend", stability=_P),
        Api("torchao.prototype.quantization.UIntxWeightOnlyConfig", stability=_P),
        Api("torchao.prototype.quantization.Int8DynamicActivationUIntxWeightConfig", stability=_P),
    ),
    docs=(
        f"{_REF}/api_ref_quantization.html",
        f"{_REF}/api_ref_prototype_quant_logger.html",
        f"{_REF}/api_ref_prototype_attention.html",
        "https://github.com/pytorch/ao/tree/main/torchao/prototype/mx_formats",
        "https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf",
    ),
)


def _first_line(err: BaseException, width: int = 160) -> str:
    text = str(err).strip().splitlines()
    return f"{type(err).__name__}: {text[0][:width] if text else ''}"


def _describe(weight: torch.Tensor) -> dict[str, Any]:
    names = list(weight.tensor_data_names)
    names += list(getattr(weight, "optional_tensor_data_names", None) or [])
    parts = {}
    for name in names:
        value = getattr(weight, name, None)
        if isinstance(value, torch.Tensor):
            shape = "×".join(str(d) for d in value.shape) or "scalar"
            parts[name] = f"{str(value.dtype).replace('torch.', '')} {shape}"
    return parts


@demo("MX and NVFP4: one small scale per block", slow=False)
def microscaling(rows: int = 128, cols: int = 256) -> dict[str, Any]:
    """Quantize a bfloat16 Linear to MXFP8, MXFP4 and NVFP4 and compare them.

    MX formats (an OCP standard) give each block of 32 values one power-of-two
    scale stored as float8_e8m0fnu. NVFP4 uses blocks of 16 with a float8
    e4m3 scale, plus one float32 scale for the whole tensor.
    """
    if cols % 32 or rows % 16:
        raise ValueError("rows must be a multiple of 16 and cols of 32")
    torch.manual_seed(0)
    reference = nn.Sequential(nn.Linear(cols, rows)).to(torch.bfloat16)
    x = torch.randn(16, cols, dtype=torch.bfloat16)
    with torch.no_grad():
        ref_out = reference(x).float()
    # EMULATED: dequantize and multiply in bfloat16. The real MX kernels need
    # an NVIDIA Blackwell GPU (compute capability 10.0).
    emulated = common.KernelPreference.EMULATED
    configs = {
        "MXFP8 (e4m3 elements)": mx.MXDynamicActivationMXWeightConfig(kernel_preference=emulated),
        "MXFP4 (e2m1 elements)": mx.MXDynamicActivationMXWeightConfig(
            kernel_preference=emulated,
            weight_dtype=torch.float4_e2m1fn_x2,
            activation_dtype=torch.float4_e2m1fn_x2,
        ),
        "NVFP4 weight-only": mx.NVFP4WeightOnlyConfig(),
        "NVFP4 dynamic activation": mx.NVFP4DynamicActivationNVFP4WeightConfig(),
    }
    rows_out = [
        {
            "format": "bfloat16",
            "stores": f"bfloat16 {rows}×{cols}",
            "bits per weight": 16.0,
            "SQNR dB": float("inf"),
        }
    ]
    for name, config in configs.items():
        model = copy.deepcopy(reference)
        try:
            aoq.quantize_(model, config)
            with torch.no_grad():
                out = model(x).float()
        except (AssertionError, RuntimeError, ImportError, ValueError) as err:
            rows_out.append({"format": name, "stores": "unavailable here: " + _first_line(err)})
            continue
        weight = model[0].weight
        stored = sum(
            getattr(weight, n).numel() * getattr(weight, n).element_size()
            for n in weight.tensor_data_names
        )
        rows_out.append(
            {
                "format": name,
                "subclass": type(weight).__name__,
                "stores": ", ".join(f"{k} {v}" for k, v in _describe(weight).items()),
                "block_size": weight.block_size,
                "scales": int(weight.scale.numel()),
                # The scales are kept in the tiled ("swizzled") layout the GPU
                # kernels read, padded to whole tiles: a small weight stores
                # more scales than elements / block_size.
                "is_swizzled_scales": getattr(weight, "is_swizzled_scales", ""),
                "bits per weight": 8 * stored / (rows * cols),
                "SQNR dB": sqnr_db(ref_out, out),
                "state_dict kB": state_dict_bytes(model) / 1e3,
            }
        )
    return {
        "rows": rows_out,
        "ScaleCalculationMode": [m.value for m in mx.ScaleCalculationMode],
        "float32 state_dict kB": state_dict_bytes(reference.float()) / 1e3,
    }


def _restore_default_logger() -> None:
    """Put back the stdout implementation of quant_logger::log_tensor.

    The enable_* helpers redefine that custom operator process-wide. Re-
    registering the original function undoes it, so later code (and the next
    run of this demo) gets the documented default again.
    """
    original = quant_logger_impl.log_tensor
    redefined = torch.library.custom_op("quant_logger::log_tensor", mutates_args=("x",))(
        original._init_fn
    )
    redefined.register_fake(lambda x, fqn, op, tag, extra=None: None)


class _Small(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.fc2 = nn.Linear(32, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


@demo("quant_logger: statistics of weights and activations")
def logger_stats(batch: int = 8) -> dict[str, Any]:
    """Log max, mean and std of every parameter and of every Linear's input.

    Before choosing a quantization recipe it helps to know where the large
    values are. The logger reports them per tensor, keyed by fully qualified
    name, through one customizable operator: quant_logger::log_tensor.
    """
    torch.manual_seed(0)
    model = _Small()
    x = torch.randn(batch, 16) * 3
    with tempfile.TemporaryDirectory() as folder:
        stats = Path(folder) / "stats.csv"
        try:
            # Redirect log_tensor to a CSV file instead of stdout.
            quant_logger.enable_log_stats_to_file(str(stats))
            quant_logger.reset_counter()
            quant_logger.log_parameter_info(model)
            # Wrap each Linear weight in an ActivationLoggingTensor: every
            # F.linear call then logs its input before running normally.
            quant_logger.add_activation_loggers(model)
            out = model(x)
            with stats.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            # The operator can also be called directly, for any tensor. Call it
            # through torch.ops: each enable_* helper defines the operator anew,
            # and the `quant_logger.log_tensor` object imported from torchao still
            # points at the replaced definition. Calling that stale object read
            # freed memory here (an intermittent std::bad_alloc).
            torch.ops.quant_logger.log_tensor(x, "input", "", "manual")
            with stats.open(newline="") as handle:
                manual = list(csv.DictReader(handle))[len(rows) :]
            # A second override: save the full tensors instead of statistics.
            saved = Path(folder) / "tensors"
            quant_logger.enable_log_tensor_save_tensors_to_disk(str(saved))
            model(x)
            files = sorted(p.name for p in saved.iterdir())
        finally:
            _restore_default_logger()
    return {
        "rows": [
            {k: (round(float(v), 4) if k in ("max_abs", "avg", "std") else v) for k, v in r.items()}
            for r in rows
        ],
        "facts": {
            "fc1.weight after add_activation_loggers": repr(model.fc1.weight),
            "output shape": tuple(out.shape),
            "files from enable_log_tensor_save_tensors_to_disk": files,
            "a direct log_tensor call": manual[0] if manual else {},
        },
    }


@demo("FP8 attention for Hopper GPUs")
def low_precision_attention() -> dict[str, Any]:
    """Swap scaled_dot_product_attention for an FP8 FlashAttention-3 kernel.

    The kernel needs an NVIDIA Hopper GPU (compute capability 9.0) and Triton.
    On other machines the attempts below show what stops each entry point.
    """

    class Attention(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return nn.functional.scaled_dot_product_attention(q, k, v)

    results: dict[str, Any] = {
        "AttentionBackend members": [b.value for b in attention.AttentionBackend],
        "HadamardMode members": [h.value for h in attention.HadamardMode],
    }
    hopper = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (9, 0)
    device = "cuda" if hopper else "cpu"
    q = torch.randn(1, 2, 64, 64, dtype=torch.bfloat16, device=device)
    try:
        model = attention.apply_low_precision_attention(
            Attention(), backend=attention.AttentionBackend.FP8_FA3
        )
        out = model(q, q, q)
        ref = nn.functional.scaled_dot_product_attention(q, q, q)
        results["apply_low_precision_attention"] = (
            f"SQNR {sqnr_db(ref.float(), out.float()):.1f} dB"
        )
    except (RuntimeError, ImportError, AssertionError) as err:
        results["apply_low_precision_attention"] = _first_line(err)
    # The kernels can also be called directly; the RoPE variant fuses the
    # rotary position embedding into the same kernel. Their module imports
    # Triton at import time, so without Triton the names are not even there.
    try:
        kernels = {"fp8_fa3_sdpa": fa3.fp8_fa3_sdpa, "fp8_fa3_rope_sdpa": fa3.fp8_fa3_rope_sdpa}
    except Unavailable as err:
        results["fp8_fa3_sdpa / fp8_fa3_rope_sdpa"] = err.reason
    else:
        results["fp8_fa3_rope_sdpa signature"] = str(
            inspect.signature(kernels["fp8_fa3_rope_sdpa"])
        )
        try:
            out = kernels["fp8_fa3_sdpa"](q, q, q)
            results["fp8_fa3_sdpa"] = f"output {tuple(out.shape)}"
        except (RuntimeError, ImportError, AssertionError) as err:
            results["fp8_fa3_sdpa"] = _first_line(err)
    results["this machine has a Hopper GPU"] = hopper
    return results


@demo("UIntx weights (gemlite)")
def uintx_configs() -> dict[str, Any]:
    """The unsigned sub-byte configs: their options, and what applying them needs."""
    configs = {
        "UIntxWeightOnlyConfig": proto_quant.UIntxWeightOnlyConfig(),
        "Int8DynamicActivationUIntxWeightConfig": proto_quant.Int8DynamicActivationUIntxWeightConfig(),
    }
    rows = []
    for name, config in configs.items():
        fields = {f.name: getattr(config, f.name) for f in dataclasses.fields(config)}
        model = nn.Sequential(nn.Linear(256, 256)).to(torch.float16)
        try:
            aoq.quantize_(model, config)
            outcome = f"runs: {type(model[0].weight).__name__}"
        except (ImportError, RuntimeError, AssertionError) as err:
            # gemlite is a Triton kernel library for GPUs; it is not a
            # dependency of torchao and is not installed here.
            outcome = _first_line(err)
        rows.append({"config": name, "fields": str(fields), "on this machine": outcome})
    return {"rows": rows}


@demo("UIntx on a GPU", slow=True, requires=("cuda", "lib:gemlite"))
def uintx_on_gpu(bit_width: int = 4) -> dict[str, Any]:
    """Apply UIntxWeightOnlyConfig where gemlite and a CUDA GPU are present."""
    require("cuda", "lib:gemlite")
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(1024, 1024)).half().cuda()
    reference = copy.deepcopy(model)
    aoq.quantize_(model, proto_quant.UIntxWeightOnlyConfig(bit_width=bit_width, group_size=64))
    x = torch.randn(16, 1024, device="cuda", dtype=torch.half)
    # quantize_ replaces the weight object; the same object means nothing happened.
    if model[0].weight is reference[0].weight:
        raise Unavailable("quantize_ left the weight unchanged.")
    return {
        "weight type": type(model[0].weight).__name__,
        "SQNR dB": sqnr_db(reference(x).float(), model(x).float()),
    }
