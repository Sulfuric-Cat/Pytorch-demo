"""Check that core/23 shows what its comments claim about attention and transformers."""

from __future__ import annotations

import itertools

import pytest
import torch

from torch_tour.core import t23_attention as topic
from torch_tour.env import Unavailable, missing


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"mask": "bool"},
        {"mask": "additive", "scale": 0.3},
        {"is_causal": True, "query_len": 6, "key_len": 6},
        {"heads": 4, "kv_heads": 2},
        {"heads": 4, "kv_heads": 1, "mask": "bool"},
        {"dropout_p": 0.5},
    ],
)
def test_attention_by_hand_matches_sdpa(kwargs):
    out = topic.sdpa_by_hand(**kwargs)
    assert out["facts"]["by hand == F.scaled_dot_product_attention"] is True
    if not kwargs.get("dropout_p"):
        assert torch.allclose(out["weights"].sum(-1), torch.ones(1))
    if kwargs.get("mask") == "bool":
        # The last two keys are hidden by the boolean mask.
        assert (out["weights"][..., -2:] == 0).all()


def test_gqa_needs_divisible_heads():
    with pytest.raises(Unavailable):
        topic.sdpa_by_hand(heads=4, kv_heads=3)


def test_mask_conventions_are_opposite():
    facts = topic.mask_conventions()["facts"]
    assert facts["SDPA: bool tril == float causal mask == is_causal"] is True
    assert facts["MHA: ~tril == float causal mask"] is True
    assert facts["MHA given tril: last row is NaN"] is True
    assert facts["MHA with every key padded: output is NaN"] is True
    # SDPA returns zeros for a fully masked row; the reference formula gives NaN.
    assert facts["SDPA, fully masked row: output"] == [0.0] * 4
    assert all(v != v for v in facts["reference formula, fully masked row: output"])
    assert facts["its values above the diagonal"] == float("-inf")
    assert facts["merge_masks mask type"] == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"batch_first": False},
        {"kdim": 5, "vdim": 3},
        {"add_bias_kv": True, "add_zero_attn": True},
        {"average_attn_weights": True, "num_heads": 2},
    ],
)
def test_multihead_attention_by_hand(kwargs):
    out = topic.multihead_attention(**kwargs)
    facts = out["facts"]
    assert facts["by hand == layer"] is True
    assert facts["by-hand weights == returned weights (batch item 1)"] is True
    assert facts["weight on padded keys (item 1)"] == 0.0
    assert facts["need_weights=False returns"] == "None"
    extra = kwargs.get("add_bias_kv", False) + kwargs.get("add_zero_attn", False)
    assert len(out["key_labels"]) == 6 + extra
    if kwargs.get("kdim"):
        assert "in_proj_weight" not in facts["parameters"]
        assert facts["parameters"]["k_proj_weight"] == (16, 5)


def test_transformer_stack_shapes_and_causality():
    facts = topic.transformer_stack()["facts"]
    assert facts["Transformer output shape (= target shape)"] == (2, 5, 16)
    assert facts["encoder output (memory) shape"] == (2, 7, 16)
    assert facts["stack layers are copies, not shared"] is True
    assert facts["parameters: encoder stack"] == 2 * facts["parameters: encoder layer"]
    assert facts["decoder positions changed by editing the last target token (masked)"] == [4]
    assert facts["... without tgt_mask"] == [0, 1, 2, 3, 4]
    assert facts["bare TransformerEncoder.norm"] == "None"


def test_post_ln_keeps_unit_spread_and_pre_ln_grows():
    curves = topic.norm_first_depth(depth=6)["curves"]["std of the residual stream"]
    post, pre = curves["post-LN (norm_first=False)"], curves["pre-LN (norm_first=True)"]
    assert all(abs(s - 1) < 0.01 for s in post)
    assert all(b > a for a, b in itertools.pairwise(pre))


def test_fast_path_runs_only_when_conditions_hold():
    on = topic.fast_path()
    assert on["facts"]["layers that ran the fused op (of 2)"] == 2
    assert on["facts"]["nested tensor used for padding"] is True
    assert on["facts"]["output at padded positions is zero"] is True
    assert on["facts"]["same values as the ordinary path (real tokens)"] is True
    for kwargs in (
        {"training_mode": True},
        {"grad_enabled": True},
        {"nhead": 3},
        {"activation": "silu (callable)"},
    ):
        off = topic.fast_path(**kwargs)["facts"]
        assert off["all conditions met"] is False
        assert off["layers that ran the fused op (of 2)"] == 0
        assert off["same values as the ordinary path (real tokens)"] is True
    # The hook sits on layer 0 only, so layer 1 still runs fused.
    hooked = topic.fast_path(hook=True)["facts"]
    assert hooked["layers that ran the fused op (of 2)"] == 1
    assert hooked["same values as the ordinary path (real tokens)"] is True
    pre = topic.fast_path(norm_first=True)["facts"]
    assert pre["layers that ran the fused op (of 2)"] == 2
    assert pre["nested tensor used for padding"] is False
    assert any("norm_first" in w for w in pre["warnings when building the encoder"])


def test_positional_encodings():
    out = topic.positional_encodings(length=16, d_model=8)
    facts = out["facts"]
    assert facts["encoder layer without positions: permuting input permutes output"] is True
    assert facts["... still true once sinusoidal positions are added"] is False
    assert facts["RoPE score(q at 3, k at 1)"] == pytest.approx(
        facts["RoPE score(q at 13, k at 11)"]
    )
    assert facts["RoPE score(q at 3, k at 1)"] != facts["RoPE score(q at 3, k at 2)"]
    assert out["table"].shape == (16, 8)
    assert torch.allclose(out["similarity"].diagonal(), torch.ones(16))


def test_task_batches():
    g = torch.Generator().manual_seed(0)
    x, y = topic.task_batch("reverse", 4, 6, g)
    assert torch.equal(y, x.flip(1))
    x, y = topic.task_batch("marked", 4, 6, g)
    marker = (x == 0).float().argmax(1)
    assert torch.equal(y[:, 0], x[torch.arange(4), marker + 1])


def test_tiny_transformer_learns_reversal():
    result: dict = {}
    records = list(topic.train_tiny_transformer(steps=120, result=result))
    assert len(records) == 120
    assert result["test accuracy (per position)"] > 0.9
    after = result["after"]["layer 0 head 0"]
    # Reversal: query i attends to key length-1-i (the anti-diagonal).
    assert torch.equal(after.argmax(-1), torch.arange(7, -1, -1))


def test_training_logs_to_tensorboard(tmp_path):
    from torch_tour import tb

    writer = tb.make_writer("core/23", run="test", root=tmp_path)
    list(topic.train_tiny_transformer(steps=3, d_model=16, writer=writer))
    writer.close()
    assert any((tmp_path / "core-23" / "test").iterdir())


def test_sdpa_backends_on_this_device():
    out = topic.sdpa_backends(seq_len=16)
    rows = {r["backend"]: r for r in out["backends"]}
    assert rows["MATH"]["status"] == "ok, same result"
    assert rows["ERROR"]["status"].startswith("No viable backend")
    assert "math" in out["facts"]["with dropout_p=0.1"]
    assert out["facts"]["WARN_FOR_UNFUSED_KERNELS default"] is False
    from torch.nn import attention

    assert attention.WARN_FOR_UNFUSED_KERNELS is False


def test_flash_registry_is_left_unchanged():
    out = topic.flash_attention_registry()
    assert out["current after activate"] == "TourToy"
    assert out["current after restore"] is None
    assert out["what the registry called"] == ["register_fn()", "handle.remove()"]
    assert out["registry after cleanup"] == out["list_flash_attention_impls()"]
    assert "TourToy" not in out["registry after cleanup"]


def test_causal_bias_variants():
    facts = topic.causal_bias(query_len=3, key_len=5)["facts"]
    assert facts["upper-left == is_causal=True"] is True
    assert facts["lower-right == bool tril(diagonal=2)"] is True
    assert facts["keys visible to each query, upper-left"] == [1, 2, 3]
    assert facts["keys visible to each query, lower-right"] == [3, 4, 5]


@pytest.mark.parametrize(
    "kind", ["causal", "causal sliding window", "prefix-LM (causal or prefix)", "none"]
)
def test_flex_attention_matches_reference(kind):
    out = topic.flex_attention_eager(kind=kind, length=32, window=8, block_size=8)
    facts = out["facts"]
    assert facts["flex_attention == reference"] is True
    assert facts["aux.lse shape (log-sum-exp per query)"] == (1, 2, 32)
    if kind == "none":
        assert facts["block sparsity (% of blocks skipped)"] == 0.0
        assert (out["blocks"] == 2).all()
    if kind == "causal":
        # Blocks above the diagonal are skipped, those below are full.
        below = torch.tril_indices(4, 4, offset=-1)
        assert (out["blocks"].triu(1) == 0).all()
        assert (out["blocks"][below[0], below[1]] == 2).all()


def test_flex_softcap_and_block_size_check():
    assert topic.flex_attention_eager(softcap=2.0, length=32)["facts"][
        "flex_attention == reference"
    ]
    with pytest.raises(Unavailable):
        topic.flex_attention_eager(length=40, block_size=16)


def test_guarded_demos_raise_unavailable_without_hardware():
    if missing("cuda") is not None:
        with pytest.raises(Unavailable):
            topic.varlen_attention()
