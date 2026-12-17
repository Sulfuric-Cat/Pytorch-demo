"""torchao/05 · Float8 training.

Float8 numbers have 8 bits: a sign, a few exponent bits and a few mantissa
bits. Recent GPUs (NVIDIA compute capability 8.9 and newer, AMD MI300) multiply
them about twice as fast as bfloat16. Training in float8 means casting the
inputs of each matmul to float8 with a scale that keeps them inside the tiny
range, multiplying, and accumulating in higher precision. torchao does that by
swapping each nn.Linear for a Float8Linear. This topic shows the formats,
why scaling is needed, the recipes, and a small training run; on a CPU the
numerics are exact but there is no speed-up.

Docs: https://docs.pytorch.org/ao/stable/api_reference/api_ref_float8.html
      https://docs.pytorch.org/ao/stable/eager_tutorials/pretraining.html
"""

from __future__ import annotations

import copy
import dataclasses
import time
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from torch_tour import data
from torch_tour.ecosystem.torchao.t01_quantize import (
    DigitNet,
    import_quietly,
    median_ms,
    single_thread,
    sqnr_db,
    test_set,
)
from torch_tour.env import Unavailable, require
from torch_tour.registry import Api, Topic, demo
from torch_tour.training import Step, grad_norm

f8 = import_quietly("torchao.float8")

TOPIC = Topic(
    id="torchao/05",
    title="Float8 training",
    summary=(
        "The float8 formats and their range and precision, why tensors need a scale before "
        "the cast, tensorwise and rowwise scaling, the Float8LinearConfig recipes, "
        "convert_to_float8_training, and a float8 training run next to float32. Training "
        "runs on a CPU through an emulated matmul; the speed-up needs a GPU with FP8."
    ),
    requires=("lib:torchao",),
    apis=(
        Api("torchao.float8.convert_to_float8_training"),
        Api("torchao.float8.Float8LinearConfig"),
        Api("torchao.float8.Float8LinearConfig.from_recipe_name"),
        Api("torchao.float8.Float8LinearRecipeName"),
        Api("torchao.float8.CastConfig"),
        Api("torchao.float8.ScalingType"),
        Api("torchao.float8.ScalingGranularity"),
        Api("torchao.float8.Float8GemmConfig"),
        Api("torch.float8_e4m3fn"),
        Api("torch.float8_e5m2"),
        Api("torch.finfo"),
    ),
    docs=(
        "https://docs.pytorch.org/ao/stable/api_reference/api_ref_float8.html",
        "https://docs.pytorch.org/ao/stable/eager_tutorials/pretraining.html",
        "https://github.com/pytorch/ao/tree/main/torchao/float8",
        "https://arxiv.org/abs/2209.05433",
    ),
)

# Module-level names only, no torch dtype objects that a missing extra could break.
FORMATS = ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz", "float8_e8m0fnu")


def _all_values(dtype: torch.dtype) -> torch.Tensor:
    """Every bit pattern of an 8-bit format, decoded to float32."""
    return torch.arange(256, dtype=torch.uint8).view(dtype).float()


@demo("The float8 formats: range against precision")
def float8_formats() -> dict[str, Any]:
    """Decode all 256 bit patterns of each 8-bit float format and compare them."""
    rows = []
    for name in FORMATS:
        dtype = getattr(torch, name)
        info = torch.finfo(dtype)
        values = _all_values(dtype)
        finite = values[values.isfinite()]
        positive = finite[finite > 0]
        rows.append(
            {
                "dtype": name,
                "max": info.max,
                "smallest normal": info.smallest_normal,
                # Subnormals extend the range below the smallest normal number
                # with fewer significant bits; e8m0 has none.
                "smallest positive": float(positive.min()),
                # eps: the gap above 1.0. 0.125 means steps of 12.5 % near 1.
                "eps": info.eps,
                "distinct finite values": int(finite.unique().numel()),
                "NaN patterns": int(values.isnan().sum()),
                "inf patterns": int(values.isinf().sum()),
            }
        )
    probes = torch.tensor([1e-6, 3e-3, 0.1, 0.3, 1.1, 300.0, 1000.0, 1e5])
    casts = [
        {
            "value": float(v),
            # Direct casts, no scale: what happens to numbers outside the range.
            "as float8_e4m3fn": float(v.to(torch.float8_e4m3fn).float()),
            "as float8_e5m2": float(v.to(torch.float8_e5m2).float()),
            "as bfloat16": float(v.to(torch.bfloat16).float()),
        }
        for v in probes
    ]
    return {
        "rows": rows,
        "casts": casts,
        # Positive values of the two training formats, for the number-line plot.
        "e4m3 values": _all_values(torch.float8_e4m3fn).unique(),
        "e5m2 values": _all_values(torch.float8_e5m2).unique(),
    }


@demo("Why scale before casting")
def scaling(spread: float = 6.0, dtype_name: str = "float8_e4m3fn") -> dict[str, Any]:
    """Cast rows of very different magnitude to float8 without and with scales.

    A tensorwise scale maps the largest |value| of the whole tensor to the
    format's max, an axiswise (rowwise) scale does that per row. The values
    are divided by the scale before the cast and multiplied back after.
    """
    dtype = getattr(torch, dtype_name)
    fmax = torch.finfo(dtype).max
    generator = torch.Generator().manual_seed(0)
    # Row r has magnitude 10**(r * spread / 7 - spread / 2): from tiny to huge.
    exponents = torch.linspace(-spread / 2, spread / 2, 8)
    x = torch.randn(8, 64, generator=generator) * (10**exponents).unsqueeze(1)

    def roundtrip(scale: torch.Tensor) -> torch.Tensor:
        # Clamp before the cast: values above the max would become NaN or
        # saturate depending on the format, so the recipes clamp explicitly.
        scaled = (x * scale).clamp(-fmax, fmax)
        return scaled.to(dtype).float() / scale

    variants = {
        "no scale": roundtrip(torch.tensor(1.0)),
        "tensorwise scale": roundtrip(fmax / x.abs().max()),
        "rowwise (axiswise) scale": roundtrip(fmax / x.abs().amax(dim=1, keepdim=True)),
    }
    per_row = {
        name: [max(min(sqnr_db(x[r], y[r]), 60.0), -10.0) for r in range(8)]
        for name, y in variants.items()
    }
    return {
        "row magnitude": (10**exponents).tolist(),
        "SQNR per row (dB, clipped to [-10, 60])": per_row,
        "overall SQNR dB": {name: sqnr_db(x, y) for name, y in variants.items()},
        "zeros after the roundtrip (underflow)": {
            name: int((y == 0).sum()) for name, y in variants.items()
        },
    }


def _describe_cast(cast: Any) -> str:
    if cast is None:
        return "(same as above)"
    if cast.scaling_type == f8.ScalingType.DISABLED:
        return "disabled: stays in high precision"
    dtype = str(cast.target_dtype).replace("torch.float8_", "")
    return f"{cast.scaling_type.value}, {cast.scaling_granularity.value}, {dtype}"


@demo("Recipes: what each matmul operand gets")
def recipes() -> dict[str, Any]:
    """Expand each Float8LinearRecipeName into its CastConfigs and GemmConfigs.

    A Linear runs three matmuls: the forward one (input × weight), and two in
    backward (grad_output × weight for grad_input, input × grad_output for
    grad_weight). Each operand of each matmul has its own cast config.
    """
    roles = {
        "input (forward)": "cast_config_input",
        "input (for grad_weight)": "cast_config_input_for_grad_weight",
        "weight (forward)": "cast_config_weight",
        "weight (for grad_input)": "cast_config_weight_for_grad_input",
        "grad_output (for grad_input)": "cast_config_grad_output",
        "grad_output (for grad_weight)": "cast_config_grad_output_for_grad_weight",
    }
    table = []
    configs = {
        r.value: f8.Float8LinearConfig.from_recipe_name(r) for r in f8.Float8LinearRecipeName
    }
    for role, field in roles.items():
        table.append(
            {"operand": role}
            | {name: _describe_cast(getattr(cfg, field)) for name, cfg in configs.items()}
        )
    gemms = [
        {"matmul": name}
        | {
            recipe: f"use_fast_accum={getattr(cfg, field).use_fast_accum}"
            for recipe, cfg in configs.items()
        }
        for name, field in (
            ("output", "gemm_config_output"),
            ("grad_input", "gemm_config_grad_input"),
            ("grad_weight", "gemm_config_grad_weight"),
        )
    ]
    # A hand-built config: rowwise everywhere, but the weight gradient matmul
    # in high precision (ScalingType.DISABLED), and slow accumulation for the
    # forward matmul too.
    rowwise = f8.CastConfig(
        scaling_type=f8.ScalingType.DYNAMIC,
        scaling_granularity=f8.ScalingGranularity.AXISWISE,
        target_dtype=torch.float8_e4m3fn,
    )
    disabled = f8.CastConfig(scaling_type=f8.ScalingType.DISABLED, target_dtype=torch.float8_e4m3fn)
    custom = f8.Float8LinearConfig(
        cast_config_input=rowwise,
        cast_config_weight=rowwise,
        cast_config_grad_output=dataclasses.replace(rowwise),
        cast_config_input_for_grad_weight=disabled,
        cast_config_grad_output_for_grad_weight=disabled,
        gemm_config_output=f8.Float8GemmConfig(use_fast_accum=False),
        round_scales_to_power_of_2=True,
    )
    # The config checks its own consistency when it is built. Here the
    # grad_weight matmul would get one float8 operand (the input, by default)
    # and one high-precision operand, which no kernel accepts.
    try:
        f8.Float8LinearConfig(
            cast_config_grad_output=rowwise,
            cast_config_grad_output_for_grad_weight=f8.CastConfig(
                scaling_type=f8.ScalingType.DISABLED
            ),
        )
        inconsistent = "accepted"
    except AssertionError as err:
        inconsistent = f"AssertionError: {err}"
    return {
        "cast configs": table,
        "gemm configs": gemms,
        "ScalingType members": [s.value for s in f8.ScalingType],
        "ScalingGranularity members": [g.value for g in f8.ScalingGranularity],
        "custom config": {role: _describe_cast(getattr(custom, f)) for role, f in roles.items()},
        "an inconsistent config": inconsistent,
        "round_scales_to_power_of_2": {
            name: cfg.round_scales_to_power_of_2 for name, cfg in configs.items()
        },
    }


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


@demo("convert_to_float8_training: the swap and its numerics")
def convert_and_compare(recipe: str = "tensorwise", keep_head: bool = True) -> dict[str, Any]:
    """Swap Linears for Float8Linear and compare outputs and gradients with float32."""
    x, y = test_set()
    torch.manual_seed(0)
    reference = DigitNet()
    model = copy.deepcopy(reference)
    config = f8.Float8LinearConfig.from_recipe_name(recipe)
    # The filter sees (module, fully qualified name). Keeping the last layer
    # in high precision is a common choice: it is small and sensitive.
    f8.convert_to_float8_training(
        model,
        module_filter_fn=(lambda m, fqn: fqn != "head") if keep_head else None,
        config=config,
    )
    modules = [
        {"module": name, "class": type(m).__name__, "weight": type(m.weight).__name__}
        for name, m in model.named_modules()
        if isinstance(m, nn.Linear)
    ]
    batch = x[:256]
    out_ref = reference(batch)
    out = model(batch)
    nn.functional.cross_entropy(out_ref, y[:256]).backward()
    nn.functional.cross_entropy(out, y[:256]).backward()
    return {
        "modules": modules,
        "facts": {
            "Float8Linear repr": repr(model.fc1),
            # Weights stay float32 Parameters; the cast happens inside each
            # forward and backward, so the optimizer is unchanged.
            "fc1.weight dtype": str(model.fc1.weight.dtype),
            "relative output error": _relative(out.detach(), out_ref.detach()),
            "relative fc1.weight.grad error": _relative(
                model.fc1.weight.grad, reference.fc1.weight.grad
            ),
            "SQNR of the logits, dB": sqnr_db(out_ref.detach(), out.detach()),
        },
    }


@demo("Training in float8 next to float32", slow=True, fast={"steps": 4})
def float8_training(
    steps: int = 120, recipe: str = "tensorwise", writer: SummaryWriter | None = None
) -> Iterator[Step]:
    """Train two copies of the same classifier, one with Float8Linear layers.

    On this CPU torch._scaled_mm is emulated, so the float8 copy computes the
    same numbers a GPU would but is slower; the curves are the point here.
    """
    x, y = data.segment_digits(n=2048, seed=0)
    x_test, y_test = test_set()
    torch.manual_seed(0)
    baseline = DigitNet()
    # Same initial weights in both copies, so any gap between the curves comes
    # from the float8 casts alone.
    model = copy.deepcopy(baseline)
    f8.convert_to_float8_training(
        model,
        module_filter_fn=lambda m, fqn: fqn != "head",
        config=f8.Float8LinearConfig.from_recipe_name(recipe),
    )
    opt_f8 = torch.optim.Adam(model.parameters(), lr=2e-3)
    opt_ref = torch.optim.Adam(baseline.parameters(), lr=2e-3)
    generator = torch.Generator().manual_seed(0)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(x), (128,), generator=generator)
        with single_thread():
            t0 = time.perf_counter()
            loss_ref = nn.functional.cross_entropy(baseline(x[idx]), y[idx])
            opt_ref.zero_grad()
            loss_ref.backward()
            opt_ref.step()
            t1 = time.perf_counter()
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
            opt_f8.zero_grad()
            loss.backward()
            norm = grad_norm(model.parameters())
            opt_f8.step()
            t2 = time.perf_counter()
            metrics = {"float32 loss": loss_ref.item(), "float32 step ms": (t1 - t0) * 1e3}
            metrics["float8 step ms"] = (t2 - t1) * 1e3
            # Test accuracy every 20 steps only: evaluating costs a forward pass.
            if step % 20 == 0 or step == steps:
                with torch.no_grad():
                    metrics["float32 accuracy"] = float(
                        (baseline(x_test).argmax(-1) == y_test).float().mean()
                    )
                    metrics["float8 accuracy"] = float(
                        (model(x_test).argmax(-1) == y_test).float().mean()
                    )
        if writer is not None:
            writer.add_scalar("float8/loss float8", loss.item(), step)
            writer.add_scalar("float8/loss float32", loss_ref.item(), step)
        yield Step(
            step=step,
            loss=loss.item(),
            lr=2e-3,
            grad_norm=norm,
            seconds=time.perf_counter() - start,
            metrics=metrics,
        )
    if writer is not None:
        writer.flush()


@demo("Float8 speed on a GPU", slow=True, requires=("cuda",))
def float8_speed(size: int = 4096, repeats: int = 20) -> dict[str, Any]:
    """Time one training step of a large Linear stack in bfloat16 and in float8."""
    require("cuda")
    # FP8 tensor cores arrived with Ada and Hopper (compute capability 8.9+).
    if torch.cuda.get_device_capability() < (8, 9):
        raise Unavailable(
            "Float8 matmuls need an NVIDIA GPU of compute capability 8.9 or newer "
            f"(found {torch.cuda.get_device_capability()})."
        )
    torch.manual_seed(0)
    base = nn.Sequential(*[nn.Linear(size, size, bias=False) for _ in range(4)]).cuda().bfloat16()
    fp8 = copy.deepcopy(base)
    f8.convert_to_float8_training(fp8)
    x = torch.randn(size, size, device="cuda", dtype=torch.bfloat16)

    def step(model: nn.Module) -> None:
        model(x).float().square().mean().backward()
        torch.cuda.synchronize()

    return {
        "bfloat16 step ms": median_ms(lambda: step(base), repeats),
        "float8 step ms": median_ms(lambda: step(fp8), repeats),
    }
