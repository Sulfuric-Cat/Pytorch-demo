"""Attention over a ragged batch

From torch-tour core/11, Masked and nested tensors. Runs on its own; needs torch.

Generated from src/torch_tour/core/t11_masked_nested.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


@contextmanager
def _quiet() -> Iterator[None]:
    """Mute the prototype warnings of torch.masked and strided nested tensors.

    MaskedTensor warns on every construction, and every operation constructs
    a new one, so a single demo would print dozens of identical lines. The
    warning filters are restored on exit.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*prototype stage.*", category=UserWarning)
        warnings.filterwarnings("ignore", message=".*not recommended to create a MaskedTensor.*")
        # Unsupported ops warn before they raise; the demos report the error itself.
        warnings.filterwarnings("ignore", message=".*not implemented in __torch_dispatch__.*")
        yield


def _ragged(lengths: list[int], features: int, seed: int = 0) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(n, features, generator=g) for n in lengths]


def nested_attention(
    lengths: tuple[int, ...] = (3, 5, 2), embed: int = 8, heads: int = 2
) -> dict[str, Any]:
    """Self-attention without padding: SDPA on an NJT, and MultiheadAttention's fast path.

    With padding, every attention call needs a key-padding mask, and padded
    queries still produce (garbage) outputs. With a nested batch each sequence
    attends only to itself, so no mask exists to get wrong.
    """
    seqs = _ragged(list(lengths), embed, seed=1)
    nested = torch.nested
    nt = nested.nested_tensor(seqs, layout=torch.jagged)
    head_dim = embed // heads
    # SDPA wants (batch, heads, length, head_dim): split the features into
    # heads, then move the head dim in front of the ragged one.
    q = nt.unflatten(-1, [heads, head_dim]).transpose(1, 2)
    with _quiet():
        attended = F.scaled_dot_product_attention(q, q, q)
    merged = attended.transpose(1, 2).flatten(-2)

    def one_by_one(s: torch.Tensor) -> torch.Tensor:
        h = s.unflatten(-1, [heads, head_dim]).transpose(0, 1)
        return F.scaled_dot_product_attention(h, h, h).transpose(0, 1).flatten(-2)

    out: dict[str, Any] = {
        "q.shape": str(q.shape),
        "SDPA output shape": str(merged.shape),
        "equals attention run per sequence": all(
            torch.allclose(one_by_one(s), r, atol=1e-6)
            for s, r in zip(seqs, merged.unbind(), strict=True)
        ),
    }

    mha = nn.MultiheadAttention(embed, heads, batch_first=True)
    with _quiet():
        strided = nested.nested_tensor(seqs)
    padded = nested.to_padded_tensor(nt, 0.0)
    pad_mask = torch.arange(padded.shape[1])[None, :] >= torch.tensor(lengths)[:, None]
    # MultiheadAttention accepts nested input only on its inference fast path:
    # eval mode, no autograd, strided layout.
    mha.eval()
    with torch.no_grad():
        try:
            nested_out, _ = mha(strided, strided, strided, need_weights=False)
        except AssertionError as err:
            # The fast path has more conditions, e.g. an even number of heads.
            out["MHA fast path, strided NT"] = "AssertionError: " + str(err).split(". ")[-1]
            return out
        padded_out, _ = mha(padded, padded, padded, key_padding_mask=pad_mask, need_weights=False)
        out["MHA fast path, strided NT: output shapes"] = [
            tuple(t.shape) for t in nested_out.unbind()
        ]
        out["equals padded input + key_padding_mask"] = all(
            torch.allclose(a, b[: a.shape[0]], atol=1e-5)
            for a, b in zip(nested_out.unbind(), padded_out, strict=True)
        )
        encoder = nn.TransformerEncoderLayer(embed, heads, dim_feedforward=16, batch_first=True)
        encoder.eval()
        out["TransformerEncoderLayer(strided NT) stays nested"] = encoder(strided).is_nested
    for name, (train, x) in {
        "MHA in train mode, strided NT": (True, strided),
        "MHA in eval mode, jagged NT": (False, nt),
    }.items():
        mha.train(train)
        try:
            with torch.no_grad():
                mha(x, x, x, need_weights=False)
            out[name] = "ok"
        except AssertionError as err:
            out[name] = "AssertionError: " + str(err).split(". ")[-1]
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(nested_attention())
