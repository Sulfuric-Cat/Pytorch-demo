"""core/23 · Attention and transformers.

Attention is a weighted average whose weights are computed from the data: every
query scores every key, a softmax turns the scores into weights, and the output
is the weighted sum of the values. Everything else in a transformer (heads,
masks, positional information, residual blocks, fused kernels) is built around
that one operation, so this topic writes it out by hand first, checks it against
the library, and then climbs up to the layers and the kernel controls.

Docs: https://docs.pytorch.org/docs/2.15/nn.html#transformer-layers
      https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html
      https://docs.pytorch.org/docs/2.15/generated/torch.nn.MultiheadAttention.html
      https://docs.pytorch.org/docs/2.15/nn.attention.html
"""

from __future__ import annotations

import contextlib
import importlib.util
import itertools
import math
import time
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import attention
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.bias import (
    CausalBias,
    CausalVariant,
    causal_lower_right,
    causal_upper_left,
)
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
from torch.nn.attention.varlen import varlen_attn, varlen_attn_out
from torch.profiler import ProfilerActivity, profile

from torch_tour import training
from torch_tour.env import Unavailable, pick_device, require
from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/23",
    title="Attention and transformers",
    summary=(
        "scaled_dot_product_attention written out by hand, the mask conventions "
        "(and where they disagree), MultiheadAttention with per-head maps, the "
        "Transformer layers and their fast path, positional encodings, a tiny "
        "transformer trained live, and torch.nn.attention: kernel selection, the "
        "flash-attention registry, causal biases and FlexAttention."
    ),
    apis=(
        Api("torch.nn.functional.scaled_dot_product_attention", stability="beta"),
        Api("torch.nn.MultiheadAttention"),
        Api("torch.nn.MultiheadAttention.merge_masks"),
        Api("torch.nn.Transformer"),
        Api("torch.nn.Transformer.generate_square_subsequent_mask"),
        Api("torch.nn.TransformerEncoder"),
        Api("torch.nn.TransformerEncoderLayer"),
        Api("torch.nn.TransformerDecoder"),
        Api("torch.nn.TransformerDecoderLayer"),
        Api("torch.nn.attention.sdpa_kernel", stability="beta"),
        Api("torch.nn.attention.SDPBackend"),
        Api("torch.nn.attention.WARN_FOR_UNFUSED_KERNELS"),
        Api("torch.nn.attention.register_flash_attention_impl"),
        Api("torch.nn.attention.activate_flash_attention_impl"),
        Api("torch.nn.attention.list_flash_attention_impls"),
        Api("torch.nn.attention.current_flash_attention_impl"),
        Api("torch.nn.attention.restore_flash_attention_impl"),
        Api("torch.nn.attention.bias.CausalBias", stability="prototype"),
        Api("torch.nn.attention.bias.CausalVariant", stability="prototype"),
        Api("torch.nn.attention.bias.causal_lower_right", stability="prototype"),
        Api("torch.nn.attention.bias.causal_upper_left", stability="prototype"),
        Api("torch.nn.attention.flex_attention.flex_attention", stability="prototype"),
        Api("torch.nn.attention.flex_attention.create_block_mask", stability="prototype"),
        Api("torch.nn.attention.flex_attention.create_mask", stability="prototype"),
        Api("torch.nn.attention.flex_attention.and_masks", stability="prototype"),
        Api("torch.nn.attention.flex_attention.or_masks", stability="prototype"),
        Api("torch.nn.attention.flex_attention.noop_mask", stability="prototype"),
        Api("torch.nn.attention.flex_attention.BlockMask", stability="prototype"),
        Api("torch.nn.attention.flex_attention.AuxRequest", stability="prototype"),
        Api("torch.nn.attention.flex_attention.AuxOutput", stability="prototype"),
        Api("torch.nn.attention.varlen.varlen_attn"),
        Api("torch.nn.attention.varlen.varlen_attn_out"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/nn.html#transformer-layers",
        "https://docs.pytorch.org/docs/2.15/nn.functional.html#attention-mechanisms",
        "https://docs.pytorch.org/docs/2.15/nn.attention.html",
        "https://docs.pytorch.org/docs/2.15/nn.attention.bias.html",
        "https://docs.pytorch.org/docs/2.15/nn.attention.flex_attention.html",
        "https://docs.pytorch.org/docs/2.15/nn.attention.varlen.html",
        "https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html",
    ),
)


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


# ---------------------------------------------------------------------------
# Scaled dot-product attention
# ---------------------------------------------------------------------------


def attention_by_hand(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference formula of F.scaled_dot_product_attention, returning the weights too."""
    q_len, k_len = query.size(-2), key.size(-2)
    scale = 1 / math.sqrt(query.size(-1)) if scale is None else scale
    bias = torch.zeros(q_len, k_len, dtype=query.dtype)
    if is_causal:
        # Query i may see keys 0..i: the triangle is anchored at the top left.
        allowed = torch.ones(q_len, k_len, dtype=torch.bool).tril()
        bias = bias.masked_fill(~allowed, float("-inf"))
    if attn_mask is not None:
        # Boolean masks say who may attend (True = keep); float masks are added.
        if attn_mask.dtype == torch.bool:
            bias = bias.masked_fill(~attn_mask, float("-inf"))
        else:
            bias = bias + attn_mask
    if enable_gqa:
        # Grouped-query attention: each key/value head serves a group of query heads.
        groups = query.size(-3) // key.size(-3)
        key = key.repeat_interleave(groups, dim=-3)
        value = value.repeat_interleave(groups, dim=-3)
    scores = query @ key.transpose(-2, -1) * scale + bias
    weights = torch.softmax(scores, dim=-1)
    if dropout_p > 0:
        weights = F.dropout(weights, p=dropout_p)
    return weights @ value, weights


@demo("scaled_dot_product_attention written out by hand")
def sdpa_by_hand(
    query_len: int = 4,
    key_len: int = 6,
    heads: int = 2,
    kv_heads: int = 2,
    head_dim: int = 8,
    mask: str = "none",
    is_causal: bool = False,
    scale: float = 0.0,
    dropout_p: float = 0.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Every argument of F.scaled_dot_product_attention, reproduced with plain tensor ops.

    `mask` is "none", "bool" (the last two keys are hidden, as padding would be)
    or "additive" (a penalty that grows with the distance between positions,
    which softens attention instead of forbidding it). `kv_heads` below `heads`
    turns on grouped-query attention (`enable_gqa=True`). `scale=0` means the
    default 1/sqrt(head_dim).
    """
    g = torch.Generator().manual_seed(seed)
    if heads % kv_heads:
        raise Unavailable(f"heads ({heads}) must be a multiple of kv_heads ({kv_heads}).")
    q = torch.randn(1, heads, query_len, head_dim, generator=g)
    k = torch.randn(1, kv_heads, key_len, head_dim, generator=g)
    v = torch.randn(1, kv_heads, key_len, head_dim, generator=g)
    attn_mask = None
    if mask == "bool":
        attn_mask = torch.ones(query_len, key_len, dtype=torch.bool)
        attn_mask[:, -2:] = False
    elif mask == "additive":
        i = torch.arange(query_len).view(-1, 1)
        j = torch.arange(key_len).view(1, -1)
        attn_mask = -0.5 * (i - j).abs().float()
    if is_causal and attn_mask is not None:
        # The function refuses both at once; fold the causal part into the mask.
        attn_mask = None
        mask = "none (is_causal cannot be combined with attn_mask)"
    kwargs: dict[str, Any] = {
        "attn_mask": attn_mask,
        "dropout_p": dropout_p,
        "is_causal": is_causal,
        "scale": scale or None,
        "enable_gqa": kv_heads != heads,
    }
    # Dropout draws from the global RNG; seed it identically before both calls.
    torch.manual_seed(seed)
    fused = F.scaled_dot_product_attention(q, k, v, **kwargs)
    torch.manual_seed(seed)
    mine, weights = attention_by_hand(q, k, v, **kwargs)
    facts: dict[str, Any] = {
        "query / key / value shapes": [tuple(q.shape), tuple(k.shape), tuple(v.shape)],
        "output shape (batch, heads, query_len, head_dim)": tuple(fused.shape),
        "mask": mask,
        "scale used": scale or 1 / math.sqrt(head_dim),
        "enable_gqa": kwargs["enable_gqa"],
        "by hand == F.scaled_dot_product_attention": bool(torch.allclose(mine, fused, atol=1e-5)),
        "max difference": float((mine - fused).abs().max()),
        # Without dropout every row of weights is a probability distribution.
        # Dropout zeroes some entries and scales the rest by 1/(1-p).
        "row sums of the weights": [round(float(s), 4) for s in weights[0, 0].sum(-1)],
    }
    if dropout_p > 0:
        # Matching dropout needs the kernel to draw its random mask exactly as
        # F.dropout does. That holds for the math kernel this CPU build uses with
        # dropout, but it is an implementation detail, not a promise.
        facts["note"] = "dropout matched because both draws started from the same seed"
    return {"weights": weights[0].detach(), "facts": facts}


@demo("Mask conventions: True means keep, or True means block?")
def mask_conventions(length: int = 5, seed: int = 0) -> dict[str, Any]:
    """The same boolean tensor means opposite things to SDPA and to MultiheadAttention.

    For `F.scaled_dot_product_attention` a boolean True means "may attend".
    For `nn.MultiheadAttention` (and so the Transformer layers) a boolean True
    in `attn_mask` or `key_padding_mask` means "must NOT attend". Float masks are
    added to the scores in both, so -inf blocks and 0 keeps everywhere, which is
    why `generate_square_subsequent_mask` returns floats.
    """
    torch.manual_seed(seed)
    embed = 8
    x = torch.randn(1, length, embed)
    mha = nn.MultiheadAttention(embed, num_heads=1, batch_first=True)
    lower = torch.ones(length, length, dtype=torch.bool).tril()
    causal_float = nn.Transformer.generate_square_subsequent_mask(length)

    # Passing an identity matrix as the values makes the output equal to the
    # attention weights, a trick that works for any mask the function accepts.
    eye = torch.eye(length).expand(1, 1, length, length)
    q = torch.randn(1, 1, length, embed)
    sdpa_bool = F.scaled_dot_product_attention(q, q, eye, attn_mask=lower)[0, 0]
    sdpa_float = F.scaled_dot_product_attention(q, q, eye, attn_mask=causal_float)[0, 0]
    sdpa_causal = F.scaled_dot_product_attention(q, q, eye, is_causal=True)[0, 0]
    with torch.no_grad():
        _, mha_float = mha(x, x, x, attn_mask=causal_float)
        # The SDPA-style mask (True = keep), handed to MultiheadAttention.
        _, mha_same_bool = mha(x, x, x, attn_mask=lower)
        _, mha_inverted = mha(x, x, x, attn_mask=~lower)
        padding = torch.zeros(1, length, dtype=torch.bool)
        padding[0, -2:] = True
        _, mha_padding = mha(x, x, x, key_padding_mask=padding)
        everything_padded = torch.ones(1, length, dtype=torch.bool)
        out_all_padded, _ = mha(x, x, x, key_padding_mask=everything_padded)

    # A row whose keys are all masked has no valid softmax.
    none_allowed = torch.ones(length, length, dtype=torch.bool)
    none_allowed[0] = False
    fused_row = F.scaled_dot_product_attention(q, q, q, attn_mask=none_allowed)[0, 0, 0]
    hand_row = attention_by_hand(q, q, q, attn_mask=none_allowed)[0][0, 0, 0]
    merged, merged_type = mha.merge_masks(causal_float, padding.float(), x)
    maps = {
        "SDPA, bool tril (True = keep)": sdpa_bool,
        "SDPA, is_causal=True": sdpa_causal,
        "MHA, generate_square_subsequent_mask": mha_float[0],
        "MHA, the same bool tril (last row NaN)": mha_same_bool[0].nan_to_num(0.0),
        "MHA, ~tril (True = block)": mha_inverted[0],
        "MHA, key_padding_mask (last 2 True)": mha_padding[0],
    }
    facts = {
        "generate_square_subsequent_mask dtype": str(causal_float.dtype),
        "its values above the diagonal": float(causal_float[0, -1]),
        "SDPA: bool tril == float causal mask == is_causal": bool(
            torch.allclose(sdpa_bool, sdpa_float) and torch.allclose(sdpa_bool, sdpa_causal)
        ),
        "MHA: ~tril == float causal mask": bool(torch.allclose(mha_inverted, mha_float)),
        # MHA reads the SDPA-style mask upside down: each query sees the FUTURE,
        # and the last query sees nothing at all.
        "MHA given tril: last row is NaN": bool(mha_same_bool[0, -1].isnan().all()),
        "MHA with every key padded: output is NaN": bool(out_all_padded.isnan().all()),
        "SDPA, fully masked row: output": fused_row.tolist()[:4],
        "reference formula, fully masked row: output": hand_row.tolist()[:4],
        "merge_masks(attn_mask, key_padding_mask) shape": tuple(merged.shape),
        # 0 = attn_mask only, 1 = key_padding_mask only, 2 = both merged.
        "merge_masks mask type": merged_type,
    }
    return {"maps": {n: m.detach() for n, m in maps.items()}, "facts": facts}


# ---------------------------------------------------------------------------
# MultiheadAttention
# ---------------------------------------------------------------------------


@demo("MultiheadAttention: projections, heads and attention maps")
def multihead_attention(
    num_heads: int = 4,
    batch_first: bool = True,
    kdim: int = 0,
    vdim: int = 0,
    add_bias_kv: bool = False,
    add_zero_attn: bool = False,
    average_attn_weights: bool = False,
    padded_keys: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """Cross-attention of 4 queries over 6 keys, recomputed from the layer's own weights.

    `kdim` / `vdim` (0 = same as embed_dim) let keys and values come from a
    source with another feature size; the layer then keeps three separate
    projection matrices instead of one stacked `in_proj_weight`. `add_bias_kv`
    appends one learned key/value to the sequence, `add_zero_attn` one all-zero
    key/value: both give every query somewhere harmless to put its weight.
    """
    torch.manual_seed(seed)
    embed, q_len, k_len, batch = 16, 4, 6, 2
    kdim, vdim = kdim or embed, vdim or embed
    mha = nn.MultiheadAttention(
        embed,
        num_heads,
        batch_first=batch_first,
        kdim=kdim,
        vdim=vdim,
        add_bias_kv=add_bias_kv,
        add_zero_attn=add_zero_attn,
    )
    query = torch.randn(batch, q_len, embed)
    key = torch.randn(batch, k_len, kdim)
    value = torch.randn(batch, k_len, vdim)
    padding = torch.zeros(batch, k_len, dtype=torch.bool)
    if padded_keys:
        padding[1, -padded_keys:] = True

    def layout(t: torch.Tensor) -> torch.Tensor:
        # Without batch_first the layer expects (sequence, batch, features).
        return t if batch_first else t.transpose(0, 1)

    out, weights = mha(
        layout(query),
        layout(key),
        layout(value),
        key_padding_mask=padding,
        average_attn_weights=average_attn_weights,
    )
    out = layout(out)
    _, no_weights = mha(layout(query), layout(key), layout(value), need_weights=False)

    # The same computation from the parameters.
    head_dim = embed // num_heads
    if mha._qkv_same_embed_dim:
        w_q, w_k, w_v = mha.in_proj_weight.chunk(3)
    else:
        w_q, w_k, w_v = mha.q_proj_weight, mha.k_proj_weight, mha.v_proj_weight
    b_q, b_k, b_v = mha.in_proj_bias.chunk(3)
    q, k, v = query @ w_q.T + b_q, key @ w_k.T + b_k, value @ w_v.T + b_v
    keep = ~padding
    key_labels = [f"k{i}" for i in range(k_len)]
    if add_bias_kv:
        k = torch.cat([k, mha.bias_k.expand(batch, 1, embed)], dim=1)
        v = torch.cat([v, mha.bias_v.expand(batch, 1, embed)], dim=1)
        keep = F.pad(keep, (0, 1), value=True)
        key_labels.append("bias_k")

    def heads(t: torch.Tensor) -> torch.Tensor:
        return t.view(batch, -1, num_heads, head_dim).transpose(1, 2)

    k, v, q = heads(k), heads(v), heads(q)
    if add_zero_attn:
        # The zero key is appended after the head split, one per head.
        k = F.pad(k, (0, 0, 0, 1))
        v = F.pad(v, (0, 0, 0, 1))
        keep = F.pad(keep, (0, 1), value=True)
        key_labels.append("zero")
    mixed, by_hand_weights = attention_by_hand(q, k, v, attn_mask=keep[:, None, None, :])
    by_hand = mha.out_proj(mixed.transpose(1, 2).reshape(batch, q_len, embed))

    per_head = (weights[1] if not average_attn_weights else weights[1].unsqueeze(0)).detach()
    facts = {
        "input layout": "(batch, seq, feature)" if batch_first else "(seq, batch, feature)",
        "output shape": tuple(layout(out).shape),
        "weights shape": tuple(weights.shape),
        "weights layout": (
            "(batch, query, key): averaged over heads"
            if average_attn_weights
            else "(batch, heads, query, key)"
        ),
        "need_weights=False returns": repr(no_weights),
        "parameters": {n: tuple(p.shape) for n, p in mha.named_parameters()},
        "by hand == layer": bool(torch.allclose(by_hand, out, atol=1e-5)),
        "by-hand weights == returned weights (batch item 1)": bool(
            torch.allclose(
                by_hand_weights[1].mean(0) if average_attn_weights else by_hand_weights[1],
                weights[1],
                atol=1e-5,
            )
        ),
        # Padding is per batch item: only item 1 had its last keys hidden.
        "weight on padded keys (item 1)": float(
            weights[1][..., k_len - padded_keys : k_len].detach().sum()
        )
        if padded_keys
        else 0.0,
    }
    return {
        "maps": per_head,
        "query_labels": [f"q{i}" for i in range(q_len)],
        "key_labels": key_labels,
        "facts": facts,
    }


# ---------------------------------------------------------------------------
# Transformer layers
# ---------------------------------------------------------------------------


def _activation(name: str) -> str | Callable[[torch.Tensor], torch.Tensor]:
    # A string picks the built-in relu or gelu; any callable works too, but only
    # the two strings (or F.relu / F.gelu themselves) keep the fused fast path.
    return {"relu": "relu", "gelu": "gelu", "silu (callable)": F.silu}[name]


@demo("Transformer layers and stacks: shapes, parameters, causality")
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


@demo("norm_first: post-LN and pre-LN through a deep stack")
def norm_first_depth(depth: int = 12, d_model: int = 32, seed: int = 0) -> dict[str, Any]:
    """Residual-stream size and gradient norms per layer, at initialization.

    Post-LN (`norm_first=False`, the original transformer and the PyTorch
    default) normalizes after each residual add, so every layer's output has
    unit spread. Pre-LN (`norm_first=True`) normalizes only the branch input,
    so the residual stream keeps growing with depth and needs the final
    LayerNorm that `TransformerEncoder(norm=...)` provides.
    """
    curves: dict[str, dict[str, list[float]]] = {
        "std of the residual stream": {},
        "grad norm of each layer's linear1": {},
    }
    # Many tiny ops: one thread avoids thread-pool overhead on a busy machine.
    with single_thread():
        for norm_first in (False, True):
            torch.manual_seed(seed)
            layer = nn.TransformerEncoderLayer(
                d_model, 4, 2 * d_model, dropout=0.0, batch_first=True, norm_first=norm_first
            )
            final = nn.LayerNorm(d_model) if norm_first else None
            with warnings.catch_warnings():
                # Pre-LN stacks warn that they cannot use nested tensors; irrelevant here.
                warnings.simplefilter("ignore", UserWarning)
                stack = nn.TransformerEncoder(layer, depth, norm=final, enable_nested_tensor=False)
            x = torch.randn(8, 10, d_model, generator=torch.Generator().manual_seed(seed))
            spreads, h = [], x
            with torch.no_grad():
                for block in stack.layers:
                    h = block(h)
                    spreads.append(float(h.std()))
            # A random projection of the output as the loss: gradients of a fixed,
            # data-independent objective, so only the architecture differs.
            direction = torch.randn(8, 10, d_model, generator=torch.Generator().manual_seed(1))
            (stack(x) * direction).sum().backward()
            name = "pre-LN (norm_first=True)" if norm_first else "post-LN (norm_first=False)"
            curves["std of the residual stream"][name] = spreads
            curves["grad norm of each layer's linear1"][name] = [
                float(block.linear1.weight.grad.norm()) for block in stack.layers
            ]
    return {"curves": curves, "layers": list(range(1, depth + 1))}


def _kernels(fn: Callable[[], Any], unique: bool = True) -> tuple[Any, list[str]]:
    """Run `fn` under the profiler and return its result and the aten ops it ran
    (each name once, sorted, unless `unique=False`, which keeps every call)."""
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        result = fn()
    names = [e.name for e in prof.events() if e.name.startswith("aten::")]
    return result, sorted(set(names)) if unique else names


_FAST_OPS = ("aten::_transformer_encoder_layer_fwd", "aten::_native_multi_head_attention")


@demo("The inference fast path of TransformerEncoder and MultiheadAttention")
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


# ---------------------------------------------------------------------------
# Positional encodings
# ---------------------------------------------------------------------------


def sinusoidal_table(length: int, d_model: int) -> torch.Tensor:
    """The fixed encoding of "Attention Is All You Need": sines and cosines of geometric
    frequencies, interleaved along the feature axis."""
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * -(math.log(1e4) / d_model))
    table = torch.zeros(length, d_model)
    table[:, 0::2] = torch.sin(position * freq)
    table[:, 1::2] = torch.cos(position * freq)
    return table


def rotary(x: torch.Tensor, positions: torch.Tensor, base: float = 1e4) -> torch.Tensor:
    """Rotary position embedding (RoPE): rotate each feature pair by position x frequency."""
    d = x.shape[-1]
    freq = base ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)
    angle = positions.float().unsqueeze(-1) * freq
    cos, sin = angle.cos(), angle.sin()
    even, odd = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = even * cos - odd * sin
    out[..., 1::2] = even * sin + odd * cos
    return out


@demo("Positional encodings: why attention needs them, and three ways to add them")
def positional_encodings(length: int = 32, d_model: int = 32, seed: int = 0) -> dict[str, Any]:
    """Attention treats its input as a set; positional information has to be added.

    Without it, permuting the tokens just permutes the output (the layer is
    permutation-equivariant), so "reverse the sequence" cannot even be
    expressed. Sinusoidal tables and learned embeddings add a position vector
    to each token; RoPE rotates queries and keys instead, so that their dot
    product depends only on the distance between positions.
    """
    torch.manual_seed(seed)
    table = sinusoidal_table(length, d_model)
    unit = F.normalize(table, dim=1)
    layer = nn.TransformerEncoderLayer(d_model, 4, 64, dropout=0.0, batch_first=True).eval()
    x = torch.randn(1, 8, d_model)
    perm = torch.randperm(8)
    learned = nn.Embedding(length, d_model)
    with torch.no_grad():
        plain_equivariant = torch.allclose(layer(x[:, perm]), layer(x)[:, perm], atol=1e-5)
        pe = table[:8]
        with_pe = torch.allclose(layer(x[:, perm] + pe), (layer(x + pe))[:, perm], atol=1e-5)

    q, k = torch.randn(d_model), torch.randn(d_model)

    def score(m: int, n: int) -> float:
        return float(rotary(q, torch.tensor(m)) @ rotary(k, torch.tensor(n)))

    return {
        "table": table,
        "similarity": unit @ unit.T,
        "facts": {
            "encoder layer without positions: permuting input permutes output": plain_equivariant,
            "... still true once sinusoidal positions are added": with_pe,
            "learned table (nn.Embedding) shape": tuple(learned.weight.shape),
            # The same offset gives the same score wherever it sits: RoPE scores
            # depend on m - n only.
            "RoPE score(q at 3, k at 1)": round(score(3, 1), 5),
            "RoPE score(q at 13, k at 11)": round(score(13, 11), 5),
            "RoPE score(q at 3, k at 2)": round(score(3, 2), 5),
            "RoPE keeps vector norms": bool(
                torch.isclose(rotary(q, torch.tensor(7)).norm(), q.norm(), atol=1e-5)
            ),
        },
    }


# ---------------------------------------------------------------------------
# A tiny transformer, trained live
# ---------------------------------------------------------------------------

_VOCAB = 10  # token 0 is reserved as the marker of the "marked" task


def task_batch(
    task: str, n: int, length: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inputs and per-position targets of a synthetic sequence task.

    "reverse": output position i must copy input position length-1-i, a purely
    positional lookup. "marked": one position holds the marker token 0, and every
    output must be the token right AFTER it, which needs two hops (find the
    marker, then look one step further), so one layer is not enough.
    """
    x = torch.randint(1, _VOCAB, (n, length), generator=generator)
    if task == "reverse":
        return x, x.flip(1)
    rows = torch.arange(n)
    where = torch.randint(0, length - 1, (n,), generator=generator)
    x[rows, where] = 0
    return x, x[rows, where + 1].unsqueeze(1).expand(n, length).clone()


class TinyTransformer(nn.Module):
    """Token embedding + positional information + TransformerEncoder + linear read-out."""

    def __init__(self, d_model: int, nhead: int, layers: int, length: int, positional: str) -> None:
        super().__init__()
        self.positional = positional
        self.tokens = nn.Embedding(_VOCAB, d_model)
        self.learned = nn.Embedding(length, d_model)
        self.register_buffer("table", sinusoidal_table(length, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, 2 * d_model, dropout=0.0, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        self.head = nn.Linear(d_model, _VOCAB)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tokens(x)
        positions = torch.arange(x.shape[1], device=x.device)
        if self.positional == "learned":
            h = h + self.learned(positions)
        elif self.positional == "sinusoidal":
            h = h + self.table[: x.shape[1]]
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(self.embed(x)))

    @torch.no_grad()
    def attention_maps(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-head attention weights of every layer for the first sequence of `x`.

        The encoder layers call their attention with need_weights=False (the
        weights are never materialized by the fused kernels), so each layer's
        attention module is called again here, on the same normalized input.
        """
        h = self.embed(x)
        maps = {}
        for i, layer in enumerate(self.encoder.layers):
            a = layer.norm1(h)
            _, w = layer.self_attn(a, a, a, need_weights=True, average_attn_weights=False)
            for head in range(w.shape[1]):
                maps[f"layer {i} head {head}"] = w[0, head].cpu()
            h = layer(h)
        return maps


def _sequence_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # cross_entropy wants the class axis second: flatten (batch, position) into one axis.
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))


def _batches(task: str, length: int, g: torch.Generator) -> Iterator[tuple[torch.Tensor, ...]]:
    # A fresh batch every step: the model cannot memorize, it must learn the rule.
    while True:
        yield task_batch(task, 128, length, g)


@demo(
    "Train a tiny transformer on a synthetic task",
    slow=True,
    fast={"steps": 15, "d_model": 16},
)
def train_tiny_transformer(
    task: str = "reverse",
    layers: int = 1,
    nhead: int = 2,
    d_model: int = 32,
    positional: str = "learned",
    length: int = 8,
    steps: int = 200,
    lr: float = 3e-3,
    seed: int = 0,
    device: str = "auto",
    writer: Any = None,
    result: dict[str, Any] | None = None,
) -> Iterator[training.Step]:
    """Fit an encoder-only transformer with `training.fit`, one record per step.

    Pass a dict as `result` to receive the attention maps before and after
    training, test accuracy and one worked example. Things to try: "reverse"
    with positional="none" cannot be learned (see the positional demo), and
    "marked" needs layers=2.
    """
    g = torch.Generator().manual_seed(seed)
    # The model's initial weights come from the global RNG.
    torch.manual_seed(seed)
    target_device = pick_device(device)
    model = TinyTransformer(d_model, nhead, layers, length, positional)
    probe, _ = task_batch(task, 1, length, torch.Generator().manual_seed(seed + 1))
    before = model.attention_maps(probe)
    model.to(target_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    with single_thread():
        yield from training.fit(
            model,
            _sequence_loss,
            optimizer,
            _batches(task, length, g),
            steps=steps,
            metrics={"accuracy": training.accuracy},
            writer=writer,
            device=target_device,
        )
        if result is not None:
            model.eval()
            x_test, y_test = task_batch(task, 512, length, g)
            with torch.no_grad():
                prediction = model(x_test.to(target_device)).argmax(-1).cpu()
            result.update(
                {
                    "before": before,
                    "after": model.attention_maps(probe.to(target_device)),
                    "tokens": [str(t) if t else "*" for t in probe[0].tolist()],
                    "example input": probe[0].tolist(),
                    "example prediction": model(probe.to(target_device))
                    .argmax(-1)[0]
                    .cpu()
                    .tolist(),
                    "test accuracy (per position)": float((prediction == y_test).float().mean()),
                    "test accuracy (whole sequence right)": float(
                        (prediction == y_test).all(dim=1).float().mean()
                    ),
                    "chance level": 1 / (_VOCAB - 1),
                }
            )


# ---------------------------------------------------------------------------
# torch.nn.attention
# ---------------------------------------------------------------------------


@demo("sdpa_kernel and SDPBackend: which kernel runs")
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


@demo("The flash-attention implementation registry")
def flash_attention_registry() -> dict[str, Any]:
    """Swap which flash-attention kernels sit behind SDPA's FLASH_ATTENTION backend.

    Provider libraries (FlashAttention 3 and 4 are pre-registered) register a
    function that installs their CUDA kernels into the dispatcher; users opt in
    with `activate_flash_attention_impl` and go back to the built-in FA2 with
    `restore_flash_attention_impl`. Activating a real implementation swaps
    kernels for the whole process, so here only a toy one is activated.
    """
    registry_before = attention.list_flash_attention_impls()
    current_before = attention.current_flash_attention_impl()
    # Where the pre-registered implementations would be imported from (read from
    # torch/nn/attention/_fa3.py and _fa4.py); both need CUDA and a separate install.
    providers = {"FA3": "flash_attn_interface", "FA4": "flash_attn.cute.interface"}

    def installed(module: str) -> bool:
        try:
            return importlib.util.find_spec(module) is not None
        except ModuleNotFoundError:
            return False

    calls: list[str] = []

    class ToyHandle:
        """What a provider returns: the registry keeps it and calls remove() on restore."""

        def remove(self) -> None:
            calls.append("handle.remove()")

    def register_toy() -> ToyHandle:
        # A real provider would call torch.library here to replace the aten flash
        # kernels for CUDA. The toy only records that it was called.
        calls.append("register_fn()")
        return ToyHandle()

    name = "TourToy"
    attention.register_flash_attention_impl(name, register_fn=register_toy)
    try:
        listed = attention.list_flash_attention_impls()
        attention.activate_flash_attention_impl(name)
        active = attention.current_flash_attention_impl()
        attention.restore_flash_attention_impl()
        after_restore = attention.current_flash_attention_impl()
        try:
            attention.activate_flash_attention_impl("NoSuchImpl")
            unknown = "accepted"
        except ValueError as err:
            unknown = str(err)
    finally:
        # Registration has no public undo; drop the toy from the private table so
        # the process looks exactly as before.
        from torch.nn.attention import _registry

        _registry._FLASH_ATTENTION_IMPLS.pop(name, None)
    return {
        "list_flash_attention_impls()": registry_before,
        "current_flash_attention_impl() (None = built-in FA2)": current_before,
        "provider packages installed": {k: installed(m) for k, m in providers.items()},
        "after registering the toy": listed,
        "current after activate": active,
        "what the registry called": calls,
        "current after restore": after_restore,
        "activating an unknown name": unknown,
        "registry after cleanup": attention.list_flash_attention_impls(),
    }


@demo("CausalBias: upper-left and lower-right causal masks")
def causal_bias(query_len: int = 4, key_len: int = 7) -> dict[str, Any]:
    """Two meanings of "causal" when there are fewer queries than keys.

    Upper-left (what `is_causal=True` does) lines query 0 up with key 0.
    Lower-right lines the LAST query up with the last key, which is what
    decoding with a KV cache needs: the new queries are the newest tokens, and
    each may see every cached key plus the new ones up to itself.
    """
    g = torch.Generator().manual_seed(0)
    q = torch.randn(1, 1, query_len, 8, generator=g)
    k = torch.randn(1, 1, key_len, 8, generator=g)
    # Identity values: the output rows are the attention weights.
    eye = torch.eye(key_len).expand(1, 1, key_len, key_len)
    upper, lower = causal_upper_left(query_len, key_len), causal_lower_right(query_len, key_len)
    w_upper = F.scaled_dot_product_attention(q, k, eye, attn_mask=upper)[0, 0]
    w_lower = F.scaled_dot_product_attention(q, k, eye, attn_mask=lower)[0, 0]
    w_flag = F.scaled_dot_product_attention(q, k, eye, is_causal=True)[0, 0]
    shift = key_len - query_len
    explicit = torch.ones(query_len, key_len, dtype=torch.bool).tril(diagonal=shift)
    w_explicit = F.scaled_dot_product_attention(q, k, eye, attn_mask=explicit)[0, 0]
    return {
        "maps": {"causal_upper_left": w_upper, "causal_lower_right": w_lower},
        "facts": {
            "type": type(lower).__name__,
            "is a CausalBias": isinstance(lower, CausalBias),
            "variants": [v.name for v in CausalVariant],
            "upper-left == is_causal=True": bool(torch.allclose(w_upper, w_flag)),
            f"lower-right == bool tril(diagonal={shift})": bool(
                torch.allclose(w_lower, w_explicit, atol=1e-6)
            ),
            "keys visible to each query, upper-left": (w_upper > 0).sum(-1).tolist(),
            "keys visible to each query, lower-right": (w_lower > 0).sum(-1).tolist(),
        },
    }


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


@demo("FlexAttention: masks and score modifications as Python functions")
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


@demo(
    "FlexAttention compiled: the same masks as one fused kernel",
    slow=True,
    requires=("inductor",),
    fast={"length": 128},
)
def flex_attention_compiled(length: int = 512, head_dim: int = 32) -> dict[str, Any]:
    """Compile flex_attention and compare it with the eager reference.

    torch.compile turns the mask_mod and score_mod into code inside one kernel,
    and the BlockMask lets that kernel skip blocks that are entirely masked.
    The first call pays for compilation (seconds); later calls with the same
    shapes reuse the kernel. Timings on a shared CPU are only indicative.
    """
    require("inductor")
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 4, length, head_dim, generator=g) for _ in range(3))
    mask_mod = _mask_mod("causal sliding window", 64)
    block_mask = create_block_mask(mask_mod, 1, 1, length, length, device="cpu")

    def alibi(score, b, h, q_idx, kv_idx):
        # A per-head linear distance penalty (ALiBi), computed inside the kernel.
        return score - (h + 1) * 0.05 * (q_idx - kv_idx).abs()

    compiled = torch.compile(flex_attention)
    try:
        start = time.perf_counter()
        out = compiled(q, k, v, score_mod=alibi, block_mask=block_mask)
        first = time.perf_counter() - start
        start = time.perf_counter()
        for _ in range(5):
            compiled(q, k, v, score_mod=alibi, block_mask=block_mask)
        warm = (time.perf_counter() - start) / 5
        with warnings.catch_warnings():
            # The eager reference warns that it is unfused; that is the point here.
            warnings.simplefilter("ignore", UserWarning)
            start = time.perf_counter()
            eager = flex_attention(q, k, v, score_mod=alibi, block_mask=block_mask)
            eager_time = time.perf_counter() - start
    finally:
        # Drop compiled code so repeated runs with other sizes do not pile up
        # recompilations against the cache limit.
        torch.compiler.reset()
    return {
        "compiled == eager": bool(torch.allclose(out, eager, atol=1e-4)),
        "first compiled call, s (includes compilation)": round(first, 2),
        "later compiled calls, ms": round(warm * 1000, 2),
        "eager reference, ms": round(eager_time * 1000, 2),
        "block sparsity %": round(block_mask.sparsity(), 2),
    }


@demo("varlen_attn: a batch of sequences without padding", requires=("cuda",))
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
