"""varlen_attn: a batch of sequences without padding

From torch-tour core/23, Attention and transformers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t23_attention.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import itertools
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.attention.varlen import varlen_attn, varlen_attn_out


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


def varlen_attention(lengths: tuple[int, ...] = (3, 7, 2), heads: int = 2) -> dict[str, Any]:
    """Pack sequences end to end and tell the kernel where each one starts.

    `cu_seq_q` / `cu_seq_k` are cumulative lengths ([0, 3, 10, 12] here), so the
    batch costs exactly the sum of its lengths: no padding, no mask. It calls
    the Flash Attention kernels, so it needs a CUDA GPU (and half precision).
    """
    device = pick_device("cuda")
    g = torch.Generator().manual_seed(0)
    total, d = sum(lengths), 32
    q, k, v = (
        torch.randn(total, heads, d, generator=g).to(device, torch.float16) for _ in range(3)
    )
    starts = [0]
    for n in lengths:
        starts.append(starts[-1] + n)
    cu_seq = torch.tensor(starts, dtype=torch.int32, device=device)
    try:
        out = varlen_attn(q, k, v, cu_seq, cu_seq, max(lengths), max(lengths))
        preallocated = torch.empty_like(q)
        varlen_attn_out(preallocated, q, k, v, cu_seq, cu_seq, max(lengths), max(lengths))
    except RuntimeError as err:
        # Flash Attention needs a recent GPU architecture; older ones refuse.
        raise Unavailable(f"varlen_attn failed on this GPU: {str(err)[:200]}") from err
    # Reference: each sequence on its own through SDPA, in (heads, time, dim) layout.
    pieces = []
    for a, b in itertools.pairwise(starts):
        piece = F.scaled_dot_product_attention(
            q[a:b].transpose(0, 1), k[a:b].transpose(0, 1), v[a:b].transpose(0, 1)
        )
        pieces.append(piece.transpose(0, 1))
    reference = torch.cat(pieces)
    return {
        "packed q shape (total tokens, heads, dim)": tuple(q.shape),
        "cu_seq": starts,
        "== per-sequence SDPA": bool(torch.allclose(out, reference, atol=2e-3)),
        "varlen_attn_out writes the same values": bool(torch.allclose(out, preallocated)),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(varlen_attention())
