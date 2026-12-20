"""sdpa_kernel and SDPBackend: which kernel runs

From torch-tour core/23, Attention and transformers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t23_attention.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn import attention
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import causal_lower_right
from torch.profiler import ProfilerActivity, profile


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def pick_device(prefer: str | None = None) -> torch.device:
    """Best device for a demo.

    `torch.accelerator` is the device-agnostic API: it reports whichever of
    cuda / mps / xpu / mtia this build and machine support, so the same code
    runs everywhere without an if-chain over backends.
    """
    if prefer and prefer != "auto":
        device = torch.device(prefer)
        if device.type != "cpu" and not _device_usable(device.type):
            raise Unavailable(
                f"Device {prefer!r} is not available on this machine.",
                "Choose 'auto' or 'cpu'.",
            )
        return device
    if torch.accelerator.is_available():
        return torch.accelerator.current_accelerator()  # type: ignore[return-value]
    return torch.device("cpu")


def _device_usable(kind: str) -> bool:
    if kind == "cuda":
        return torch.cuda.is_available()
    if kind == "mps":
        return torch.backends.mps.is_available()
    if kind == "xpu":
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    acc = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    return acc is not None and acc.type == kind


def _kernels(fn: Callable[[], Any], unique: bool = True) -> tuple[Any, list[str]]:
    """Run `fn` under the profiler and return its result and the aten ops it ran
    (each name once, sorted, unless `unique=False`, which keeps every call)."""
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        result = fn()
    names = [e.name for e in prof.events() if e.name.startswith("aten::")]
    return result, sorted(set(names)) if unique else names


def sdpa_backends(seq_len: int = 64, head_dim: int = 32, seed: int = 0) -> dict[str, Any]:
    """Restrict F.scaled_dot_product_attention to one backend at a time.

    The function picks the fastest kernel whose constraints the inputs meet;
    `sdpa_kernel` narrows the candidates (for a test, a benchmark or to rule a
    kernel out while debugging). Which kernels exist depends on the device:
    flash, memory-efficient and cuDNN attention are GPU kernels, but this CPU
    build has its own fused "flash" kernel for CPU too.
    """
    g = torch.Generator().manual_seed(seed)
    device = pick_device()
    q, k, v = (torch.randn(1, 4, seq_len, head_dim, generator=g).to(device) for _ in range(3))
    reference = F.scaled_dot_product_attention(q, k, v)
    rows = []
    for backend in SDPBackend.__members__.values():
        try:
            with sdpa_kernel(backend):
                out, ops = _kernels(lambda: F.scaled_dot_product_attention(q, k, v))
            kernel = [op for op in ops if op.startswith("aten::_scaled_dot_product")]
            status = "ok, same result" if torch.allclose(out, reference, atol=1e-4) else "differs"
        except RuntimeError as err:
            kernel, status = [], str(err).split(".")[0]
        rows.append({"backend": backend.name, "status": status, "kernel": ", ".join(kernel)})

    def chosen(**kwargs: Any) -> str:
        _, ops = _kernels(lambda: F.scaled_dot_product_attention(q, k, v, **kwargs))
        return ", ".join(op for op in ops if op.startswith("aten::_scaled_dot_product"))

    # set_priority=True makes the list order a preference order rather than a set.
    # Observed on this CPU build: its selector still tries its flash kernel first.
    with sdpa_kernel([SDPBackend.MATH, SDPBackend.FLASH_ATTENTION], set_priority=True):
        math_first = chosen()

    # WARN_FOR_UNFUSED_KERNELS only affects the attention-bias subclasses (such as
    # CausalBias): when set, they warn with the reasons fused kernels were skipped.
    saved = attention.WARN_FOR_UNFUSED_KERNELS
    attention.WARN_FOR_UNFUSED_KERNELS = True
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # Fewer queries than keys: a square causal bias would simply become is_causal.
            half = seq_len // 2
            bias = causal_lower_right(half, seq_len)
            F.scaled_dot_product_attention(q[:, :, :half], k, v, attn_mask=bias)
    finally:
        attention.WARN_FOR_UNFUSED_KERNELS = saved
    return {
        "backends": rows,
        "facts": {
            "device": str(device),
            "default choice": chosen(),
            "with is_causal=True": chosen(is_causal=True),
            "with dropout_p=0.1": chosen(dropout_p=0.1),
            "with a float mask": chosen(attn_mask=torch.zeros(seq_len, seq_len, device=device)),
            "[MATH, FLASH_ATTENTION] with set_priority=True": math_first,
            "WARN_FOR_UNFUSED_KERNELS default": saved,
            "warnings with it set, CausalBias input": [str(w.message) for w in caught],
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(sdpa_backends())
