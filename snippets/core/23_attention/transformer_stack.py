"""Transformer layers and stacks: shapes, parameters, causality

From torch-tour core/23, Attention and transformers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t23_attention.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@contextlib.contextmanager
def single_thread() -> Iterator[None]:
    """Run tiny training steps on one intra-op thread, then restore the setting.

    Splitting matrices of a few hundred elements over a thread pool costs more
    than it saves, and on a busy machine the pool can make each step much slower.
    """
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(saved)


def _activation(name: str) -> str | Callable[[torch.Tensor], torch.Tensor]:
    # A string picks the built-in relu or gelu; any callable works too, but only
    # the two strings (or F.relu / F.gelu themselves) keep the fused fast path.
    return {"relu": "relu", "gelu": "gelu", "silu (callable)": F.silu}[name]


def transformer_stack(
    d_model: int = 16,
    nhead: int = 4,
    num_encoder_layers: int = 2,
    num_decoder_layers: int = 2,
    norm_first: bool = False,
    activation: str = "relu",
    seed: int = 0,
) -> dict[str, Any]:
    """Build each of the five classes and check what flows through them.

    An encoder layer is self-attention plus a feed-forward block, each wrapped
    in a residual connection and a LayerNorm. A decoder layer adds a
    cross-attention block that reads the encoder output ("memory"). The stacks
    deep-copy the layer they are given, so the copies do not share weights.
    """
    torch.manual_seed(seed)
    act = _activation(activation)
    common: dict[str, Any] = {
        "dim_feedforward": 4 * d_model,
        "dropout": 0.0,
        "activation": act,
        "batch_first": True,
        "norm_first": norm_first,
    }
    enc_layer = nn.TransformerEncoderLayer(d_model, nhead, **common)
    dec_layer = nn.TransformerDecoderLayer(d_model, nhead, **common)
    with warnings.catch_warnings():
        # With norm_first=True the encoder warns that it cannot use nested tensors.
        warnings.simplefilter("ignore", UserWarning)
        encoder = nn.TransformerEncoder(enc_layer, num_encoder_layers)
    decoder = nn.TransformerDecoder(dec_layer, num_decoder_layers)
    model = nn.Transformer(
        d_model,
        nhead,
        num_encoder_layers=num_encoder_layers,
        num_decoder_layers=num_decoder_layers,
        **common,
    )
    src = torch.randn(2, 7, d_model)
    tgt = torch.randn(2, 5, d_model)
    causal = nn.Transformer.generate_square_subsequent_mask(tgt.shape[1])
    with torch.no_grad(), single_thread():
        memory = encoder(src)
        decoded = decoder(tgt, memory, tgt_mask=causal, tgt_is_causal=True)
        full = model(src, tgt, tgt_mask=causal)
        # Change the LAST target token: with a causal mask no earlier position
        # may react, because no query can see a key that lies in its future.
        changed = tgt.clone()
        changed[:, -1] += 1.0
        full_changed = model(src, changed, tgt_mask=causal)
        without_mask = model(src, changed)
        plain = model(src, tgt)

    def count(m: nn.Module) -> int:
        return sum(p.numel() for p in m.parameters())

    reacted = (full_changed - full).abs().amax(dim=(0, 2))
    reacted_unmasked = (without_mask - plain).abs().amax(dim=(0, 2))
    return {
        "facts": {
            "encoder output (memory) shape": tuple(memory.shape),
            "decoder output shape": tuple(decoded.shape),
            "Transformer output shape (= target shape)": tuple(full.shape),
            "parameters: encoder layer": count(enc_layer),
            "parameters: decoder layer (extra cross-attention)": count(dec_layer),
            "parameters: encoder stack": count(encoder),
            "parameters: nn.Transformer": count(model),
            "stack layers are copies, not shared": bool(
                encoder.layers[0].linear1.weight.data_ptr()
                != encoder.layers[1].linear1.weight.data_ptr()
            ),
            # nn.Transformer adds a final LayerNorm to both stacks; a bare
            # TransformerEncoder only has one if you pass norm=...
            "nn.Transformer encoder.norm": type(model.encoder.norm).__name__,
            "bare TransformerEncoder.norm": repr(encoder.norm),
            "decoder positions changed by editing the last target token (masked)": [
                int(i) for i in (reacted > 1e-6).nonzero().flatten()
            ],
            "... without tgt_mask": [int(i) for i in (reacted_unmasked > 1e-6).nonzero().flatten()],
        },
        "layer": [n for n, _ in enc_layer.named_children()],
        "decoder layer": [n for n, _ in dec_layer.named_children()],
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(transformer_stack())
