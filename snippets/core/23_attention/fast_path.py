"""The inference fast path of TransformerEncoder and MultiheadAttention

From torch-tour core/23, Attention and transformers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t23_attention.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.profiler import ProfilerActivity, profile


def _activation(name: str) -> str | Callable[[torch.Tensor], torch.Tensor]:
    # A string picks the built-in relu or gelu; any callable works too, but only
    # the two strings (or F.relu / F.gelu themselves) keep the fused fast path.
    return {"relu": "relu", "gelu": "gelu", "silu (callable)": F.silu}[name]


def _kernels(fn: Callable[[], Any], unique: bool = True) -> tuple[Any, list[str]]:
    """Run `fn` under the profiler and return its result and the aten ops it ran
    (each name once, sorted, unless `unique=False`, which keeps every call)."""
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        result = fn()
    names = [e.name for e in prof.events() if e.name.startswith("aten::")]
    return result, sorted(set(names)) if unique else names


_FAST_OPS = ("aten::_transformer_encoder_layer_fwd", "aten::_native_multi_head_attention")


def fast_path(
    training_mode: bool = False,
    grad_enabled: bool = False,
    batch_first: bool = True,
    nhead: int = 4,
    norm_first: bool = False,
    activation: str = "relu",
    hook: bool = False,
    padding: bool = True,
) -> dict[str, Any]:
    """Check the documented conditions, then look at which kernels actually ran.

    In inference the encoder layer can run as one fused op
    (`_transformer_encoder_layer_fwd`), and with a padding mask the encoder
    packs the batch into a nested tensor so padded tokens cost nothing. Any
    unmet condition silently falls back to the ordinary modules, which compute
    the same values.
    """
    torch.manual_seed(0)
    d_model = 24  # divisible by 2, 3 and 4 heads
    layer = nn.TransformerEncoderLayer(
        d_model,
        nhead,
        48,
        dropout=0.0,
        activation=_activation(activation),
        batch_first=batch_first,
        norm_first=norm_first,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=True)
    encoder.train(training_mode)
    # A do-nothing hook on the first layer, as one might add to inspect activations.
    handle = encoder.layers[0].register_forward_pre_hook(lambda m, a: None) if hook else None
    x = torch.randn(2, 6, d_model)
    mask = torch.zeros(2, 6, dtype=torch.bool)
    if padding:
        mask[1, 4:] = True  # the second sequence has two padding tokens at the end
    src = x if batch_first else x.transpose(0, 1)
    conditions = {
        "eval mode (not training)": not training_mode,
        "autograd off (no_grad / inference_mode) or no param requires grad": not grad_enabled,
        "batch_first=True": batch_first,
        "even number of heads": nhead % 2 == 0,
        "activation is relu or gelu": activation in ("relu", "gelu"),
        "no forward hooks (checked per layer)": not hook,
    }

    def run() -> torch.Tensor:
        with torch.set_grad_enabled(grad_enabled), warnings.catch_warnings():
            # The fused path builds an (old-layout) nested tensor and warns that
            # nested tensors are a prototype; the warning is about internals here.
            warnings.simplefilter("ignore", UserWarning)
            return encoder(src, src_key_padding_mask=mask if padding else None)

    try:
        out, calls = _kernels(run, unique=False)
        ops = sorted(set(calls))
        saved = torch.backends.mha.get_fastpath_enabled()
        try:
            # The global switch that forces the ordinary path, for comparison.
            torch.backends.mha.set_fastpath_enabled(False)
            reference = run()
        finally:
            torch.backends.mha.set_fastpath_enabled(saved)
    finally:
        if handle is not None:
            handle.remove()
    out_b = out if batch_first else out.transpose(0, 1)
    ref_b = reference if batch_first else reference.transpose(0, 1)
    real = ~mask
    return {
        "conditions": conditions,
        "facts": {
            "all conditions met": all(conditions.values()),
            # Each layer decides on its own: a hook on layer 0 only slows layer 0.
            "layers that ran the fused op (of 2)": calls.count(_FAST_OPS[0]),
            "nested tensor used for padding": "aten::_nested_tensor_from_mask" in ops,
            "same values as the ordinary path (real tokens)": bool(
                torch.allclose(out_b[real], ref_b[real], atol=1e-5)
            ),
            # The fused path drops padded tokens entirely and returns zeros there;
            # the ordinary path computes (meaningless) values for them.
            "output at padded positions is zero": bool((out_b[~real] == 0).all())
            if padding
            else "no padding",
            "warnings when building the encoder": [str(w.message)[:120] for w in caught],
            "norm_first": norm_first,
        },
        "ops": [op for op in ops if "transformer" in op or "nested" in op or "attention" in op],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(fast_path())
