"""torchao/04 · PT2E graph quantization.

`quantize_` (torchao/01) swaps weights module by module in eager mode. PT2E
quantization works on the whole graph instead: torch.export captures the
model, a backend-specific Quantizer marks which edges of the graph should be
quantized, observers record value ranges during calibration, and convert
inserts quantize/dequantize (q/dq) pairs. A backend (inductor, ExecuTorch's
XNNPACK) then recognises "dq → op → q" patterns and fuses them into real
integer kernels. This flow replaces the deprecated torch.ao.quantization FX
graph mode.

Docs: https://docs.pytorch.org/ao/stable/pt2e_quantization/index.html
      https://docs.pytorch.org/ao/stable/pt2e_quantization/pt2e_quant_ptq.html
      https://docs.pytorch.org/ao/stable/pt2e_quantization/pt2e_quant_qat.html
      https://docs.pytorch.org/ao/stable/pt2e_quantization/pt2e_quantizer.html
      https://docs.pytorch.org/ao/stable/pt2e_quantization/pt2e_quant_x86_inductor.html
"""

from __future__ import annotations

import time
import warnings
from collections import Counter
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from torch_tour import data
from torch_tour.ecosystem.torchao.t01_quantize import (
    import_quietly,
    median_ms,
    single_thread,
    sqnr_db,
    test_set,
    trained_classifier,
)
from torch_tour.registry import Api, Topic, demo
from torch_tour.training import Step, grad_norm

pt2e = import_quietly("torchao.quantization.pt2e")
qpt2e = import_quietly("torchao.quantization.pt2e.quantize_pt2e")
quantizer_api = import_quietly("torchao.quantization.pt2e.quantizer")
x86 = import_quietly("torchao.quantization.pt2e.quantizer.x86_inductor_quantizer")

_PT2E = "https://docs.pytorch.org/ao/stable/pt2e_quantization"

TOPIC = Topic(
    id="torchao/04",
    title="PT2E graph quantization",
    summary=(
        "Quantizing an exported graph: a Quantizer written from scratch, prepare_pt2e and its "
        "observers, convert_pt2e and the q/dq nodes it inserts, the observers compared, the "
        "X86 inductor quantizer lowered with torch.compile, per-node numeric debugging, and "
        "quantization-aware training with prepare_qat_pt2e."
    ),
    requires=("lib:torchao",),
    apis=(
        Api("torchao.quantization.pt2e.quantize_pt2e.prepare_pt2e", url=f"{_PT2E}/index.html"),
        Api(
            "torchao.quantization.pt2e.quantize_pt2e.prepare_qat_pt2e",
            url=f"{_PT2E}/pt2e_quant_qat.html",
        ),
        Api("torchao.quantization.pt2e.quantize_pt2e.convert_pt2e", url=f"{_PT2E}/index.html"),
        Api("torchao.quantization.pt2e.quantizer.Quantizer", url=f"{_PT2E}/pt2e_quantizer.html"),
        Api(
            "torchao.quantization.pt2e.quantizer.QuantizationSpec",
            url=f"{_PT2E}/pt2e_quantizer.html",
        ),
        Api(
            "torchao.quantization.pt2e.quantizer.QuantizationAnnotation",
            url=f"{_PT2E}/pt2e_quantizer.html",
        ),
        Api(
            "torchao.quantization.pt2e.quantizer.SharedQuantizationSpec",
            url=f"{_PT2E}/pt2e_quantizer.html",
        ),
        Api("torchao.quantization.pt2e.MinMaxObserver", url=f"{_PT2E}/pt2e_quantizer.html"),
        Api(
            "torchao.quantization.pt2e.MovingAverageMinMaxObserver",
            url=f"{_PT2E}/pt2e_quantizer.html",
        ),
        Api("torchao.quantization.pt2e.HistogramObserver", url=f"{_PT2E}/pt2e_quantizer.html"),
        Api(
            "torchao.quantization.pt2e.PerChannelMinMaxObserver",
            url=f"{_PT2E}/pt2e_quantizer.html",
        ),
        Api(
            "torchao.quantization.pt2e.MovingAveragePerChannelMinMaxObserver",
            url=f"{_PT2E}/pt2e_quant_qat.html",
        ),
        Api(
            "torchao.quantization.pt2e.FusedMovingAvgObsFakeQuantize",
            url=f"{_PT2E}/pt2e_quant_qat.html",
        ),
        Api(
            "torchao.quantization.pt2e.quantizer.x86_inductor_quantizer.X86InductorQuantizer",
            url=f"{_PT2E}/pt2e_quant_x86_inductor.html",
        ),
        Api(
            "torchao.quantization.pt2e.quantizer.x86_inductor_quantizer."
            "get_default_x86_inductor_quantization_config",
            url=f"{_PT2E}/pt2e_quant_x86_inductor.html",
        ),
        Api("torchao.quantization.pt2e.generate_numeric_debug_handle", url=f"{_PT2E}/index.html"),
        Api(
            "torchao.quantization.pt2e.prepare_for_propagation_comparison",
            url=f"{_PT2E}/index.html",
        ),
        Api("torchao.quantization.pt2e.extract_results_from_loggers", url=f"{_PT2E}/index.html"),
        Api("torchao.quantization.pt2e.compare_results", url=f"{_PT2E}/index.html"),
        Api(
            "torchao.quantization.pt2e.move_exported_model_to_eval",
            url=f"{_PT2E}/pt2e_quant_qat.html",
        ),
        Api(
            "torchao.quantization.pt2e.move_exported_model_to_train",
            url=f"{_PT2E}/pt2e_quant_qat.html",
        ),
        Api(
            "torchao.quantization.pt2e.allow_exported_model_train_eval",
            url=f"{_PT2E}/pt2e_quant_qat.html",
        ),
    ),
    docs=(
        f"{_PT2E}/index.html",
        f"{_PT2E}/pt2e_quant_ptq.html",
        f"{_PT2E}/pt2e_quant_qat.html",
        f"{_PT2E}/pt2e_quantizer.html",
        f"{_PT2E}/pt2e_quant_x86_inductor.html",
    ),
)


class LinearInt8Quantizer(quantizer_api.Quantizer if quantizer_api else object):  # type: ignore[misc]
    """A complete Quantizer in a few lines: int8 static quantization of every linear.

    A Quantizer only annotates. For each node it wants quantized it records a
    QuantizationSpec per input edge and for the output; prepare_pt2e turns
    each spec into an observer, convert_pt2e into a q/dq pair.
    """

    def __init__(self, per_channel: bool = True, share_relu: bool = True, qat: bool = False):
        super().__init__()
        self.per_channel = per_channel
        self.share_relu = share_relu
        self.qat = qat

    def _act_spec(self) -> Any:
        # Static activation quantization: one scale for the whole tensor,
        # learned from calibration data. HistogramObserver searches for a
        # clipping range that minimises error instead of taking the raw min/max.
        ctor = pt2e.HistogramObserver.with_args(eps=2**-12)
        if self.qat:
            # For QAT the observer sits inside a fake quantizer, so training
            # sees the rounding.
            ctor = pt2e.FusedMovingAvgObsFakeQuantize.with_args(
                observer=pt2e.MovingAverageMinMaxObserver,
                quant_min=-128,
                quant_max=127,
                dtype=torch.int8,
                eps=2**-12,
            )
        return quantizer_api.QuantizationSpec(
            dtype=torch.int8,
            quant_min=-128,
            quant_max=127,
            qscheme=torch.per_tensor_affine,
            is_dynamic=False,
            observer_or_fake_quant_ctr=ctor,
        )

    def _weight_spec(self) -> Any:
        observer = pt2e.PerChannelMinMaxObserver if self.per_channel else pt2e.MinMaxObserver
        qscheme = torch.per_channel_symmetric if self.per_channel else torch.per_tensor_symmetric
        ctor = observer.with_args(eps=2**-12)
        if self.qat:
            ctor = pt2e.FusedMovingAvgObsFakeQuantize.with_args(
                observer=pt2e.MovingAveragePerChannelMinMaxObserver
                if self.per_channel
                else pt2e.MovingAverageMinMaxObserver,
                quant_min=-127,
                quant_max=127,
                dtype=torch.int8,
                qscheme=qscheme,
                eps=2**-12,
            )
        # Weights are symmetric (zero point 0) with the range -127..127, which
        # integer kernels prefer: no zero-point correction term in the matmul.
        return quantizer_api.QuantizationSpec(
            dtype=torch.int8,
            quant_min=-127,
            quant_max=127,
            qscheme=qscheme,
            ch_axis=0,
            is_dynamic=False,
            observer_or_fake_quant_ctr=ctor,
        )

    def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
        act, weight = self._act_spec(), self._weight_spec()
        for node in model.graph.nodes:
            if node.op != "call_function" or node.target != torch.ops.aten.linear.default:
                continue
            x, w = node.args[0], node.args[1]
            node.meta["quantization_annotation"] = quantizer_api.QuantizationAnnotation(
                input_qspec_map={x: act, w: weight}, output_qspec=act, _annotated=True
            )
            users = list(node.users)
            if (
                self.share_relu
                and len(users) == 1
                and users[0].target == torch.ops.aten.relu.default
            ):
                # ReLU only clips, so its output can reuse the linear's scale:
                # a SharedQuantizationSpec ties the two observers together.
                relu = users[0]
                relu.meta["quantization_annotation"] = quantizer_api.QuantizationAnnotation(
                    input_qspec_map={},
                    output_qspec=quantizer_api.SharedQuantizationSpec(node),
                    _annotated=True,
                )
        return model

    def validate(self, model: torch.fx.GraphModule) -> None:
        """Called after annotate; a real backend checks its constraints here."""


def _target(target: Any) -> str:
    text = str(target)
    return getattr(target, "__name__", text) if text.startswith("<") else text


def graph_rows(gm: torch.fx.GraphModule) -> list[dict[str, Any]]:
    """Nodes as plain rows, for viz.compiler.fx_mermaid."""
    rows = []
    for node in gm.graph.nodes:
        if node.op == "call_module" and node.target == "_guards_fn":
            continue
        target = _target(node.target)
        rows.append(
            {
                "name": node.name,
                "op": node.op,
                "target": target.replace("quantized_decomposed.", "").replace(".default", ""),
                "inputs": [arg.name for arg in node.all_input_nodes],
            }
        )
    return rows


def op_counts(gm: torch.fx.GraphModule) -> dict[str, int]:
    """Operators by name; observer modules are counted by their class."""
    names = Counter(
        _target(n.target).replace(".default", "").replace("quantized_decomposed.", "")
        if n.op == "call_function"
        # get_submodule, not named_modules(): a shared observer is one module
        # under two names, and named_modules() lists it only once.
        else type(gm.get_submodule(n.target)).__name__
        for n in gm.graph.nodes
        if n.op in ("call_function", "call_module") and n.target != "_guards_fn"
    )
    return dict(names.most_common())


@demo("A Quantizer from scratch: prepare, calibrate, convert")
def custom_quantizer(
    calibration_batches: int = 4, per_channel: bool = True, share_relu: bool = True
) -> dict[str, Any]:
    """Quantize the trained classifier with LinearInt8Quantizer and look at each stage."""
    x, y = test_set()
    model = trained_classifier()
    with torch.no_grad():
        reference = model(x)
    # Step 1: capture. PT2E works on the module that torch.export produces.
    exported = torch.export.export(model, (x[:8],)).module()
    # prepare_pt2e and convert_pt2e rewrite the graph in place, so each stage
    # is recorded before the next one changes it.
    rows = {"exported": graph_rows(exported)}
    counts = {"exported": op_counts(exported)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Step 2: prepare. The quantizer annotates; prepare inserts observers.
        prepared = qpt2e.prepare_pt2e(exported, LinearInt8Quantizer(per_channel, share_relu))
        rows["prepared"], counts["prepared"] = graph_rows(prepared), op_counts(prepared)
        observers_before = sum(1 for n, _ in prepared.named_modules() if "activation_post" in n)
        # Step 3: calibrate. Running data through records value ranges.
        with torch.no_grad():
            for batch in x.split(len(x) // max(calibration_batches, 1))[:calibration_batches]:
                prepared(batch)
        observers = [
            {
                "observer": name,
                "type": type(module).__name__,
                "min": float(module.min_val.min()) if module.min_val.numel() else None,
                "max": float(module.max_val.max()) if module.max_val.numel() else None,
                "scales": int(module.calculate_qparams()[0].numel()),
            }
            for name, module in prepared.named_modules()
            if "activation_post_process" in name
        ]
        # Step 4: convert. Observers become q/dq pairs with frozen parameters.
        converted = qpt2e.convert_pt2e(prepared)
        rows["converted"], counts["converted"] = graph_rows(converted), op_counts(converted)
    with torch.no_grad():
        out = converted(x)
    return {
        "rows": rows,
        "op counts": counts,
        "observers": observers,
        "facts": {
            "observers inserted by prepare": observers_before,
            "q/dq nodes after convert": sum(
                count for op, count in op_counts(converted).items() if "quantize" in op
            ),
            "SQNR of the logits, dB": sqnr_db(reference, out),
            "max |logit difference|": float((reference - out).abs().max()),
            "accuracy float / quantized": f"{float((reference.argmax(-1) == y).float().mean()):.3f}"
            f" / {float((out.argmax(-1) == y).float().mean()):.3f}",
        },
    }


@demo("Observers: how a value range becomes a scale")
def observers(outlier: float = 20.0, outliers: int = 40, samples: int = 4096) -> dict[str, Any]:
    """Feed the same activations, with outliers in channel 0, to several observers.

    Each observer turns what it saw into (scale, zero_point). The per-tensor
    observers must stretch one range over the outliers, which coarsens the
    steps for every value; a per-channel observer confines that to channel 0.
    """
    generator = torch.Generator().manual_seed(0)
    values = torch.randn(samples, 8, generator=generator).abs()
    values[:outliers, 0] *= outlier
    candidates = {
        "MinMaxObserver": pt2e.MinMaxObserver(dtype=torch.int8, qscheme=torch.per_tensor_affine),
        # Averages the min/max of successive batches instead of taking the
        # extremes, so a single unusual batch moves the range less.
        "MovingAverageMinMaxObserver": pt2e.MovingAverageMinMaxObserver(
            dtype=torch.int8, qscheme=torch.per_tensor_affine
        ),
        # Searches the histogram for the range with the least L2 error. With
        # 256 levels and rare outliers, that is almost the full range.
        "HistogramObserver": pt2e.HistogramObserver(
            dtype=torch.int8, qscheme=torch.per_tensor_affine
        ),
        # One range per channel (column here, ch_axis=1).
        "PerChannelMinMaxObserver": pt2e.PerChannelMinMaxObserver(
            dtype=torch.int8, qscheme=torch.per_channel_affine, ch_axis=1
        ),
    }
    rows = []
    ranges = {}
    for name, observer in candidates.items():
        for batch in values.split(512):
            observer(batch)
        scale, zero_point = observer.calculate_qparams()
        if name == "PerChannelMinMaxObserver":
            shape = (1, -1)
            q = torch.clamp(
                torch.round(values / scale.reshape(shape)) + zero_point.reshape(shape), -128, 127
            )
            deq = (q - zero_point.reshape(shape)) * scale.reshape(shape)
        else:
            q = torch.clamp(torch.round(values / scale) + zero_point, -128, 127)
            deq = (q - zero_point) * scale
        low = float(((-128 - zero_point) * scale).min())
        high = float(((127 - zero_point) * scale).max())
        ranges[name] = (low, high)
        rows.append(
            {
                "observer": name,
                "scales": int(scale.numel()),
                "scale (first)": float(scale.flatten()[0]),
                "zero_point (first)": int(zero_point.flatten()[0]),
                "representable range": f"{low:.3g} .. {high:.3g}",
                "values clipped": int((values > high).sum()),
                "SQNR dB": sqnr_db(values, deq),
                "SQNR dB, channels 1-7": sqnr_db(values[:, 1:], deq[:, 1:]),
            }
        )
    return {"values": values.flatten(), "ranges": ranges, "rows": rows}


@demo("X86InductorQuantizer, lowered with torch.compile", slow=True, requires=("inductor",))
def x86_inductor(repeats: int = 20) -> dict[str, Any]:
    """The quantizer torchao ships for x86 CPUs, and inductor's fused int8 kernels."""
    x, y = test_set()
    model = trained_classifier()
    quantizer = x86.X86InductorQuantizer()
    quantizer.set_global(x86.get_default_x86_inductor_quantization_config())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prepared = qpt2e.prepare_pt2e(torch.export.export(model, (x[:8],)).module(), quantizer)
        with torch.no_grad():
            prepared(x[:256])
        converted = qpt2e.convert_pt2e(prepared)
    results: dict[str, dict[str, float]] = {}
    try:
        with torch.no_grad():
            for label, module in (("float32", model), ("PT2E int8", converted)):
                start = time.perf_counter()
                compiled = torch.compile(module)
                out = compiled(x)
                first = time.perf_counter() - start
                results[label] = {
                    # Without compile, the q/dq graph runs op by op in float.
                    "eager ms": median_ms(lambda m=module: m(x), repeats),
                    "compiled ms": median_ms(lambda c=compiled: c(x), repeats),
                    "first compiled call s": first,
                    "accuracy": float((out.argmax(-1) == y).float().mean()),
                }
    finally:
        torch.compiler.reset()
    return {"timings": results, "op counts after convert": op_counts(converted)}


@demo("Numeric debugger: where does the error come from?")
def numeric_debugger() -> dict[str, Any]:
    """Compare every intermediate output of the float and the quantized graph."""
    x, _ = test_set()
    model = trained_classifier()
    exported = torch.export.export(model, (x[:8],))
    # Tag every node with a debug handle. The handles survive prepare and
    # convert, which is how nodes of the two graphs are matched up afterwards.
    pt2e.generate_numeric_debug_handle(exported)
    quantizer = x86.X86InductorQuantizer()
    quantizer.set_global(x86.get_default_x86_inductor_quantization_config())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prepared = qpt2e.prepare_pt2e(exported.module(), quantizer)
        with torch.no_grad():
            prepared(x[:256])
        converted = qpt2e.convert_pt2e(prepared)
        # Loggers record the output of every tagged node during one forward.
        reference_logged = pt2e.prepare_for_propagation_comparison(exported.module())
        quantized_logged = pt2e.prepare_for_propagation_comparison(converted)
        with torch.no_grad():
            reference_logged(x[:256])
            quantized_logged(x[:256])
    comparison = pt2e.compare_results(
        pt2e.extract_results_from_loggers(reference_logged),
        pt2e.extract_results_from_loggers(quantized_logged),
    )
    rows = []
    for info, summary in comparison.items():
        result = summary.results[0]
        rows.append(
            {
                "node": info.name,
                "reference node": summary.ref_node_name,
                "quantized node": summary.actual_node_name,
                "SQNR dB": float(result.sqnr),
                "MSE": float(result.mse_loss),
            }
        )
    return {"rows": rows}


@demo("QAT on an exported graph: prepare_qat_pt2e", slow=True, fast={"steps": 4})
def qat_pt2e(
    steps: int = 60, lr: float = 3e-4, writer: SummaryWriter | None = None
) -> Iterator[Step]:
    """Fine-tune the classifier with fake quantizers in the graph, then convert."""
    x_test, y_test = test_set()
    x, y = data.segment_digits(n=2048, seed=0)
    model = trained_classifier()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Export in train mode so the graph is a training graph; the QAT
        # quantizer inserts FusedMovingAvgObsFakeQuantize modules.
        exported = torch.export.export(model.train(), (x[:8],)).module()
        prepared = qpt2e.prepare_qat_pt2e(exported, LinearInt8Quantizer(qat=True))
    fake_quantizers = sum(
        isinstance(m, pt2e.FusedMovingAvgObsFakeQuantize) for m in prepared.modules()
    )
    # An exported module has no train()/eval() of its own: these helpers switch
    # the ops that differ (dropout, batch norm) by rewriting the graph.
    # allow_exported_model_train_eval makes .train() and .eval() call them.
    pt2e.allow_exported_model_train_eval(prepared)
    optimizer = torch.optim.Adam(prepared.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(0)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(x), (128,), generator=generator)
        with single_thread(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pt2e.move_exported_model_to_train(prepared)
            loss = nn.functional.cross_entropy(prepared(x[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            norm = grad_norm(prepared.parameters())
            optimizer.step()
            prepared.eval()
            with torch.no_grad():
                acc = float((prepared(x_test).argmax(-1) == y_test).float().mean())
            metrics = {"fake-quant accuracy": acc, "fake quantizers": float(fake_quantizers)}
            if step == steps:
                pt2e.move_exported_model_to_eval(prepared)
                converted = qpt2e.convert_pt2e(prepared)
                with torch.no_grad():
                    out = converted(x_test)
                metrics["converted accuracy"] = float((out.argmax(-1) == y_test).float().mean())
        if writer is not None:
            writer.add_scalar("pt2e_qat/loss", loss.item(), step)
            writer.add_scalar("pt2e_qat/accuracy", acc, step)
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
