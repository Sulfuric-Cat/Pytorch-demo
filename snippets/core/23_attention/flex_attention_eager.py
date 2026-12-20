"""FlexAttention: masks and score modifications as Python functions

From torch-tour core/23, Attention and transformers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t23_attention.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import (
    AuxOutput,
    AuxRequest,
    BlockMask,
    and_masks,
    create_block_mask,
    create_mask,
    flex_attention,
    noop_mask,
    or_masks,
)


class Unavailable(RuntimeError):
    """A feature cannot run on this machine. `reason` says why, `fix` how to enable it."""

    def __init__(self, reason: str, fix: str = "") -> None:
        super().__init__(reason if not fix else f"{reason} {fix}")
        self.reason = reason
        self.fix = fix


def _mask_mod(kind: str, window: int) -> Callable[..., torch.Tensor]:
    """A mask_mod: (batch, head, q_idx, kv_idx) -> bool, True where attention is allowed."""

    def causal(b, h, q_idx, kv_idx):
        return q_idx >= kv_idx

    def sliding(b, h, q_idx, kv_idx):
        return (q_idx - kv_idx).abs() <= window

    def prefix(b, h, q_idx, kv_idx):
        # The first `window` tokens see each other freely (a prompt prefix).
        return kv_idx < window

    if kind == "causal":
        return causal
    if kind == "causal sliding window":
        return and_masks(causal, sliding)
    if kind == "prefix-LM (causal or prefix)":
        return or_masks(causal, prefix)
    return noop_mask


def flex_attention_eager(
    kind: str = "causal sliding window",
    length: int = 64,
    window: int = 16,
    block_size: int = 16,
    softcap: float = 0.0,
) -> dict[str, Any]:
    """Describe the attention pattern with two small functions and let flex_attention apply it.

    `mask_mod(b, h, q_idx, kv_idx) -> bool` says which pairs may attend;
    `score_mod(score, b, h, q_idx, kv_idx) -> score` rewrites individual
    scores (relative biases, soft-capping). `create_block_mask` records which
    blocks of the score matrix are empty, partial or full, so a compiled kernel
    can skip the empty ones entirely. Called without torch.compile, as here,
    flex_attention runs an unfused reference version (and warns about it).
    """
    if length % block_size:
        raise Unavailable(f"length ({length}) must be a multiple of block_size ({block_size}).")
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 2, length, 16, generator=g) for _ in range(3))
    mask_mod = _mask_mod(kind, window)
    dense = create_mask(mask_mod, 1, 1, length, length, device="cpu")
    block_mask = create_block_mask(
        mask_mod, 1, 1, length, length, device="cpu", BLOCK_SIZE=block_size
    )

    # The cap is captured as a tensor, not a Python float: flex_attention traces
    # score_mod even in eager mode, and a float that changes between calls is
    # turned into a symbolic float, which the tracer then rejects.
    cap = torch.tensor(softcap)

    def capped(score, b, h, q_idx, kv_idx):
        # Soft-capping squashes scores into (-cap, cap) smoothly (Gemma 2 style).
        return cap * torch.tanh(score / cap)

    score_mod = capped if softcap > 0 else None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out, aux = flex_attention(
            q,
            k,
            v,
            score_mod=score_mod,
            block_mask=block_mask,
            return_aux=AuxRequest(lse=True),
        )
    # The same thing through SDPA, with the dense boolean mask and capped scores.
    if softcap > 0:
        scores = q @ k.transpose(-1, -2) / math.sqrt(16)
        scores = softcap * torch.tanh(scores / softcap)
        scores = scores.masked_fill(~dense, float("-inf"))
        reference = torch.softmax(scores, -1) @ v
    else:
        reference = F.scaled_dot_product_attention(q, k, v, attn_mask=dense)
    # Block grid: 2 = full block, 1 = partial (mask_mod still evaluated), 0 = skipped.
    blocks = dense[0, 0].reshape(length // block_size, block_size, length // block_size, block_size)
    allowed = blocks.sum(dim=(1, 3))
    grid = torch.where(allowed == block_size**2, 2, torch.where(allowed > 0, 1, 0))
    return {
        "mask": dense[0, 0].float(),
        "blocks": grid,
        "facts": {
            "is a BlockMask": isinstance(block_mask, BlockMask),
            "BlockMask shape": tuple(block_mask.shape),
            "block sparsity (% of blocks skipped)": round(block_mask.sparsity(), 2),
            "dense mask: % of pairs allowed": round(float(dense.float().mean()) * 100, 2),
            "flex_attention == reference": bool(torch.allclose(out, reference, atol=1e-5)),
            "aux output type": type(aux).__name__,
            "is an AuxOutput": isinstance(aux, AuxOutput),
            "aux.lse shape (log-sum-exp per query)": tuple(aux.lse.shape),
            # torch warns about the unfused path once per process, not every call.
            "warning without torch.compile": str(caught[0].message).split(" - ")[0]
            if caught
            else "(already issued earlier in this process)",
        },
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(flex_attention_eager())
