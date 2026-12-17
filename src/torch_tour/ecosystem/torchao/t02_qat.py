"""torchao/02 · Quantization-aware training.

Post-training quantization rounds a finished model and hopes the rounding
errors cancel out. Quantization-aware training (QAT) lets the model see the
rounding while it is still training: "fake quantizers" round weights and
activations to the target grid in the forward pass but keep everything in
float, and the gradient flows straight through the rounding. After a short
fine-tune the same config converts the model to real low-bit weights, which
now sit where the model expects them.

Docs: https://docs.pytorch.org/ao/stable/api_reference/api_ref_qat.html
      https://docs.pytorch.org/ao/stable/eager_tutorials/finetuning.html
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from torch_tour import data
from torch_tour.ecosystem.torchao.t01_quantize import (
    accuracy,
    import_quietly,
    single_thread,
    sqnr_db,
    test_set,
    trained_classifier,
)
from torch_tour.registry import Api, Topic, demo
from torch_tour.training import Step, grad_norm

aoq = import_quietly("torchao.quantization")
qat = import_quietly("torchao.quantization.qat")
qat_linear = import_quietly("torchao.quantization.qat.linear")
# QAT's convert step imports the MX prototype lazily, which logs a harmless
# warning about an enum the first time; importing it here keeps that quiet.
_mx = import_quietly("torchao.prototype.mx_formats")

_QAT = "https://docs.pytorch.org/ao/stable/api_reference/api_ref_qat.html"

TOPIC = Topic(
    id="torchao/02",
    title="Quantization-aware training",
    summary=(
        "Fake quantization and its straight-through gradient, QATConfig with its prepare and "
        "convert steps, custom fake-quantize configs for weights, activations and embeddings, "
        "learnable scales, switching fake quantization off and on, and post-training versus "
        "quantization-aware accuracy on a trained classifier."
    ),
    requires=("lib:torchao",),
    apis=(
        Api("torchao.quantization.qat.QATConfig"),
        Api("torchao.quantization.qat.QATStep"),
        Api("torchao.quantization.qat.FakeQuantizeConfigBase"),
        Api("torchao.quantization.qat.IntxFakeQuantizeConfig"),
        Api("torchao.quantization.qat.IntxFakeQuantizeConfig.group_size"),
        Api("torchao.quantization.qat.IntxFakeQuantizeConfig.is_symmetric"),
        Api("torchao.quantization.qat.Float8FakeQuantizeConfig"),
        Api("torchao.quantization.qat.FakeQuantizerBase"),
        Api("torchao.quantization.qat.IntxFakeQuantizer"),
        Api("torchao.quantization.qat.IntxFakeQuantizer.forward"),
        Api("torchao.quantization.qat.Float8FakeQuantizer"),
        Api("torchao.quantization.qat.Float8FakeQuantizer.forward"),
        Api("torchao.quantization.qat.FakeQuantizedLinear"),
        Api("torchao.quantization.qat.FakeQuantizedLinear.forward"),
        Api("torchao.quantization.qat.FakeQuantizedEmbedding"),
        Api("torchao.quantization.qat.FakeQuantizedEmbedding.forward"),
        Api("torchao.quantization.qat.initialize_fake_quantizers"),
        Api("torchao.quantization.qat.linear.enable_linear_fake_quant"),
        Api("torchao.quantization.qat.linear.disable_linear_fake_quant"),
        Api("torchao.quantization.quantize_"),
    ),
    docs=(
        _QAT,
        "https://docs.pytorch.org/ao/stable/eager_tutorials/finetuning.html",
        "https://github.com/pytorch/ao/blob/main/torchao/quantization/qat/README.md",
    ),
)


def _first_line(err: BaseException, width: int = 150) -> str:
    text = str(err).strip().splitlines()
    return f"{type(err).__name__}: {text[0][:width] if text else ''}"


@demo("Fake quantization and the straight-through gradient")
def fake_quantization(bits: int = 4, group_size: int = 8) -> dict[str, Any]:
    """Round values to an int or float8 grid while keeping them float, and look at the gradient."""
    config = qat.IntxFakeQuantizeConfig(
        getattr(torch, f"int{bits}"), group_size=group_size, is_symmetric=True
    )
    quantizer = qat.IntxFakeQuantizer(config)
    float8 = qat.Float8FakeQuantizer(qat.Float8FakeQuantizeConfig())
    # One row of 64 evenly spaced values: groups of `group_size` neighbours share
    # a scale, so a ramp shows a separate staircase per group.
    ramp = torch.linspace(-1.0, 1.0, 64).reshape(1, 64).requires_grad_()
    stepped = quantizer.forward(ramp)
    stepped.sum().backward()
    # Float8 rounds to a floating-point grid: fine steps near zero, coarse ones
    # near the largest value, unlike the even integer staircase.
    f8 = float8.forward(ramp.detach())
    return {
        "x": ramp.detach().flatten(),
        "int fake-quantized": stepped.detach().flatten(),
        "float8 fake-quantized": f8.flatten(),
        # Rounding has zero derivative almost everywhere, which would stop all
        # learning. QAT passes the gradient through the rounding unchanged (the
        # straight-through estimator). A few values at the top of each group
        # get zero gradient instead; they are counted in the facts below.
        "gradient": ramp.grad.flatten(),
        "facts": {
            "output dtype (still float)": str(stepped.dtype),
            "distinct values, int grid": int(stepped.detach().unique().numel()),
            "distinct values, float8 grid": int(f8.unique().numel()),
            "levels per group (2**bits)": 2**bits,
            "config.group_size": config.group_size,
            "config.is_symmetric": config.is_symmetric,
            "config.granularity": str(config.granularity),
            "config.mapping_type": str(config.mapping_type),
            "isinstance(config, FakeQuantizeConfigBase)": isinstance(
                config, qat.FakeQuantizeConfigBase
            ),
            "isinstance(quantizer, FakeQuantizerBase)": isinstance(
                quantizer, qat.FakeQuantizerBase
            ),
            "values with zero gradient (top of the grid)": int((ramp.grad == 0).sum()),
        },
    }


def _modules(model: nn.Module) -> list[dict[str, str]]:
    rows = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear | nn.Embedding):
            weight = module.weight
            rows.append(
                {
                    "module": name,
                    "class": type(module).__name__,
                    "weight": type(weight).__name__,
                    "weight fake quantizer": str(
                        getattr(getattr(module, "weight_fake_quantizer", None), "config", "")
                    )[:90],
                    "activation fake quantizer": str(
                        getattr(getattr(module, "activation_fake_quantizer", None), "config", "")
                    )[:90],
                }
            )
    return rows


@demo("prepare, fake-quantized training, convert")
def prepare_and_convert(bits: int = 4) -> dict[str, Any]:
    """The two steps of QATConfig on the trained classifier, and what each one swaps."""
    x, y = test_set()
    base = aoq.Int8DynamicActivationIntxWeightConfig(
        weight_dtype=getattr(torch, f"int{bits}"), weight_granularity=aoq.PerGroup(32)
    )
    model = trained_classifier()
    with torch.no_grad():
        float_logits = model(x)
    # Step 1: prepare. Each Linear becomes a FakeQuantizedLinear, a Linear that
    # runs its input and weight through fake quantizers first. Weights stay float
    # Parameters, so any optimizer can train them.
    aoq.quantize_(model, qat.QATConfig(base, step="prepare"))
    prepared = _modules(model)
    with torch.no_grad():
        fake_logits = model(x)
        # The quantizers can be switched off per layer, for example to warm up
        # in float or to compare. Off means exactly the float model.
        model.apply(qat_linear.disable_linear_fake_quant)
        off_logits = model(x)
        model.apply(qat_linear.enable_linear_fake_quant)
        on_again = model(x)
    # Step 2: convert. The same base config now really quantizes: fake
    # quantized layers become plain Linears with quantized weight subclasses.
    aoq.quantize_(model, qat.QATConfig(base, step=qat.QATStep.CONVERT))
    with torch.no_grad():
        converted_logits = model(x)

    # Which PTQ configs can serve as a QAT base config here?
    bases = {
        "Int8DynamicActivationIntxWeightConfig": base,
        "IntxWeightOnlyConfig": aoq.IntxWeightOnlyConfig(weight_dtype=torch.int4),
        "Int8WeightOnlyConfig": aoq.Int8WeightOnlyConfig(),
        "Float8DynamicActivationFloat8WeightConfig": (
            aoq.Float8DynamicActivationFloat8WeightConfig()
        ),
    }
    support = []
    for name, config in bases.items():
        # A one-layer stand-in: the question is only whether the config is accepted.
        trial = nn.Sequential(nn.Linear(64, 64))
        row = {"base config": name}
        for step in (qat.QATStep.PREPARE, qat.QATStep.CONVERT):
            try:
                aoq.quantize_(trial, qat.QATConfig(config, step=step))
                row[step.value] = "ok"
            except (ValueError, AssertionError, ImportError, RuntimeError) as err:
                row[step.value] = _first_line(err, 90)
                break
        support.append(row)
    return {
        "after prepare": prepared,
        "after convert": _modules(model),
        "facts": {
            "QATStep members": [s.value for s in qat.QATStep],
            "SQNR fake-quant vs float, dB": sqnr_db(float_logits, fake_logits),
            "fake quant off equals float": bool(torch.equal(off_logits, float_logits)),
            "on again equals first fake-quant pass": bool(torch.equal(on_again, fake_logits)),
            # High: the fake quantizers simulate the converted model's numerics.
            "SQNR converted vs fake-quant, dB": sqnr_db(fake_logits, converted_logits),
            "accuracy float / fake-quant / converted": (
                f"{float((float_logits.argmax(-1) == y).float().mean()):.3f} / "
                f"{float((fake_logits.argmax(-1) == y).float().mean()):.3f} / "
                f"{float((converted_logits.argmax(-1) == y).float().mean()):.3f}"
            ),
        },
        "base config support": support,
    }


class _Bag(nn.Module):
    """An embedding bag and two Linears: something with both kinds of weights."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(50, 32)
        self.fc = nn.Linear(32, 32)
        self.out = nn.Linear(32, 4)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.out(torch.relu(self.fc(self.emb(tokens).mean(1))))


@demo("Custom fake-quantize configs, embeddings and learnable scales")
def custom_configs() -> dict[str, Any]:
    """QATConfig built from fake-quantize configs instead of a PTQ config.

    Useful for experiments with schemes that have no PTQ config yet. The price:
    without a base config, convert has nothing to convert to.
    """
    torch.manual_seed(0)
    tokens = torch.randint(0, 50, (8, 5))

    # Activations: int8, one scale per token (row), asymmetric because ReLU
    # outputs are not centred on zero. Weights: int4 in groups of 16.
    act = qat.IntxFakeQuantizeConfig(torch.int8, "per_token", is_symmetric=False)
    weight = qat.IntxFakeQuantizeConfig(torch.int4, group_size=16, is_symmetric=True)
    model = _Bag()
    aoq.quantize_(model, qat.QATConfig(activation_config=act, weight_config=weight, step="prepare"))
    linears = _modules(model)

    # Embeddings are lookups, not matmuls: only their weight is fake-quantized,
    # and quantize_ needs a filter that selects them.
    aoq.quantize_(
        model,
        qat.QATConfig(weight_config=weight, step="prepare"),
        filter_fn=lambda module, fqn: isinstance(module, nn.Embedding),
    )
    with_embedding = _modules(model)
    is_fake_embedding = isinstance(model.emb, qat.FakeQuantizedEmbedding)
    is_fake_linear = isinstance(model.fc, qat.FakeQuantizedLinear)
    out = model.emb.forward(tokens)

    try:
        aoq.quantize_(
            model, qat.QATConfig(activation_config=act, weight_config=weight, step="convert")
        )
        convert = "converted"
    except ValueError as err:
        convert = _first_line(err)

    # Float8 fake quantization for activations and weights.
    f8_model = _Bag()
    f8 = qat.Float8FakeQuantizeConfig()
    aoq.quantize_(f8_model, qat.QATConfig(activation_config=f8, weight_config=f8, step="prepare"))

    # Learnable scales: with is_dynamic=False and range_learning=True the scale
    # becomes an nn.Parameter that the optimizer trains. It must be initialised
    # from real data before training, which initialize_fake_quantizers does.
    learned = _Bag()
    learnable = qat.IntxFakeQuantizeConfig(
        torch.int4, group_size=16, is_symmetric=True, is_dynamic=False, range_learning=True
    )
    aoq.quantize_(learned, qat.QATConfig(weight_config=learnable, step="prepare"))
    scale_before = learned.fc.weight_fake_quantizer.scale
    qat.initialize_fake_quantizers(learned, (tokens,))
    scale = learned.fc.weight_fake_quantizer.scale
    return {
        "Linears after prepare": linears,
        "after preparing the embedding too": with_embedding,
        "Float8FakeQuantizeConfig": _modules(f8_model),
        "facts": {
            "model.emb is a FakeQuantizedEmbedding": is_fake_embedding,
            "model.fc is a FakeQuantizedLinear": is_fake_linear,
            "embedding output": str(tuple(out.shape)),
            "convert without a base config": convert,
            "scale before initialize_fake_quantizers": str(scale_before),
            "scale after": f"{type(scale).__name__} {tuple(scale.shape)}",
            "scale requires_grad": scale.requires_grad,
            "learnable scales among the parameters": [
                name for name, _ in learned.named_parameters() if name.endswith("scale")
            ],
        },
    }


GRANULARITIES = {"per row (PerAxis(0))": None, "group of 32": 32, "group of 64": 64}


@demo(
    "Post-training versus quantization-aware: accuracy at low bit widths",
    slow=True,
    fast={"steps": 6},
)
def ptq_versus_qat(
    bits: int = 2,
    granularity: str = "per row (PerAxis(0))",
    steps: int = 150,
    lr: float = 5e-4,
    writer: SummaryWriter | None = None,
) -> Iterator[Step]:
    """Fine-tune the trained classifier with fake quantization and compare it with PTQ.

    Both start from the same float weights. PTQ rounds them as they are; QAT
    trains a few steps through the fake quantizers first, so the weights move
    to values that survive the rounding. A float fine-tune of the same length
    is the control: it shows the gain comes from QAT, not from more training.
    """
    group = GRANULARITIES[granularity]
    weight_dtype = getattr(torch, f"int{bits}")
    base = aoq.IntxWeightOnlyConfig(
        weight_dtype=weight_dtype,
        granularity=aoq.PerAxis(0) if group is None else aoq.PerGroup(group),
    )
    x_test, y_test = test_set()
    x, y = data.segment_digits(n=2048, seed=0)

    float_acc = accuracy(trained_classifier(), x_test, y_test)
    ptq = trained_classifier()
    aoq.quantize_(ptq, base)
    ptq_acc = accuracy(ptq, x_test, y_test)

    model = trained_classifier()
    aoq.quantize_(model, qat.QATConfig(base, step="prepare"))
    control = trained_classifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    control_opt = torch.optim.Adam(control.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(0)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(x), (128,), generator=generator)
        # One thread for the small matmuls (see single_thread); the block
        # ends before the yield, so the notebook never runs with it set.
        with single_thread():
            model.train()
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            norm = grad_norm(model.parameters())
            optimizer.step()
            control_loss = nn.functional.cross_entropy(control(x[idx]), y[idx])
            control_opt.zero_grad()
            control_loss.backward()
            control_opt.step()
            model.eval()
            metrics = {
                # With fake quantization on, evaluation already shows the accuracy
                # the converted model will have.
                "QAT (fake-quant) accuracy": accuracy(model, x_test, y_test),
                "PTQ accuracy": ptq_acc,
                "float accuracy": float_acc,
            }
            if step == steps:
                # The control is quantized with the same config, after the same
                # amount of float training.
                aoq.quantize_(control, base)
                aoq.quantize_(model, qat.QATConfig(base, step="convert"))
                metrics["QAT converted accuracy"] = accuracy(model, x_test, y_test)
                metrics["float fine-tune, then PTQ"] = accuracy(control, x_test, y_test)
        if writer is not None:
            writer.add_scalar("qat/loss", loss.item(), step)
            for name, value in metrics.items():
                writer.add_scalar(f"qat/{name}", value, step)
        yield Step(
            step=step,
            loss=loss.item(),
            lr=lr,
            grad_norm=norm,
            seconds=time.perf_counter() - start,
            metrics=metrics,
        )
    if writer is not None:
        writer.flush()
