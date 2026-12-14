"""Check that core/17 shows what its comments claim about torch.func."""

from __future__ import annotations

import torch

from torch_tour.core import t17_func as topic


def test_grad_transforms():
    out = topic.grad_transforms(point=2.0)
    assert torch.equal(out["grad(f)(x) = 3x²"], torch.tensor([3.0, 12.0, 27.0]))
    gradient, value = out["grad_and_value(f)(x)"]
    assert value.item() == 36.0 and torch.equal(gradient, out["grad(f)(x) = 3x²"])
    assert out["x.requires_grad afterwards"] is False
    assert out["grad(grad(t³))(point)"].item() == 12.0
    assert out["has_aux=True returns (gradient, aux)"][1]["largest"].item() == 3.0
    assert "scalar Tensor" in out["grad of a non-scalar function"]


def test_products_match_the_jacobian():
    out = topic.products()
    assert torch.allclose(out["vjp_fn(u) = uᵀ·J"], out["u @ jacobian"])
    assert torch.allclose(out["jvp(f, (x,), (v,)) = J·v"], out["jacobian @ v"])
    assert out["... equals the Jacobian"] is True


def test_jacrev_and_jacfwd_agree_for_tall_and_wide():
    tall = topic.jacobians(inputs=3, outputs=9)
    assert tall["shape (outputs, inputs)"] == (9, 3)
    assert tall["jacrev and jacfwd agree"] and tall["jacrev(chunk_size=2) agrees"]
    assert tall["the better fit for this shape"] == "jacfwd"
    assert tall["jacfwd(jacrev(f))(x).shape"] == (9, 3, 3)
    wide = topic.jacobians(inputs=9, outputs=3)
    assert wide["jacrev and jacfwd agree"] is True
    assert wide["the better fit for this shape"] == "jacrev"


def test_functional_call_replaces_parameters_without_touching_the_module():
    out = topic.functional_modules()
    assert torch.allclose(out["with the module's own parameters"], out["model(x)"])
    assert torch.equal(out["with zeros for every parameter"], torch.zeros(2))
    assert out["the module itself is unchanged"] is True
    assert torch.equal(out["two dicts (weight from one, bias from the other)"], torch.ones(2))
    assert out["... and equals .backward()"] is True
    assert "Unexpected key(s): 'oops'" in out["strict=True with a wrong key"]
    assert torch.equal(
        out["tied weights, new first.weight, tie_weights=True"], torch.full((2,), 2.0)
    )
    assert out["... differs from that with tie_weights=False"] is True
    assert "tie_weights=False" in out["different values for both tied names"]
    assert torch.equal(out["... with tie_weights=False (eye·1 + 0·1)"], torch.ones(2))


def test_mlp_hessian_is_symmetric_and_has_the_known_entry():
    out = topic.mlp_hessian(hidden=3, seed=1)
    count = sum(out["parameter blocks (name: count)"].values())
    assert count == 2 * 3 + 3 + 3 + 1
    assert out["hessian"].shape == (count, count)
    assert out["symmetric"] and out["hessian == jacfwd(jacrev(loss))"]
    assert abs(out["d²loss / d(output bias)²"] - 2.0) < 1e-5
    assert abs(out["hessian"][-1, -1].item() - 2.0) < 1e-5


def test_vmap_shapes():
    rows = {r["call"]: r for r in topic.vmap_basics()}
    assert rows["vmap(torch.dot)(A, A)"]["output shape"] == (2,)
    assert rows["vmap(f, in_dims=1)(A)"]["output shape"] == (3, 2)
    assert rows["vmap(f, in_dims=1, out_dims=1)(A)"]["output shape"] == (2, 3)
    assert rows["vmap(vmap(mul, (None, 0)), (0, None))(x, y)"]["output shape"] == (3, 4)
    assert rows["torch.vmap is torch.func.vmap"]["meaning"] == "True"


def test_vmap_randomness_modes():
    assert "randomness error mode" in next(
        v for k, v in topic.vmap_randomness("error").items() if k.startswith("vmap(")
    )
    assert topic.vmap_randomness("different")["distinct values in the batch"] == 5
    assert topic.vmap_randomness("same")["distinct values in the batch"] == 1


def test_per_sample_gradients_three_ways():
    out = topic.per_sample_gradients(batch=5, seed=2)
    assert out["vmap equals the loop"] and out["the naive Jacobian equals the loop"]
    assert out["mean of per-sample gradients equals the batch gradient"] is True
    assert out["shapes from vmap(grad)"]["0.weight"] == (5, 8, 4)
    assert all(len(v) == 5 for v in out["norms"].values())
    assert torch.allclose(
        torch.tensor(out["norms"]["vmap(grad)"]), torch.tensor(out["norms"]["Python loop"])
    )


def test_ensemble_matches_a_loop_and_learns():
    out = topic.ensemble(members=3, steps=60, seed=0)
    assert out["vmap output equals the loop"] is True
    assert out["stacked parameter shapes"]["0.weight"] == (3, 16, 1)
    assert len(out["predictions"]) == 3 and len(out["mean"]) == len(out["x"])
    untrained = topic.ensemble(members=3, steps=0, seed=0)
    assert untrained["vmap output equals the loop"] is True
    for before, after in zip(
        untrained["final loss per member"], out["final loss per member"], strict=True
    ):
        assert after < before
    assert torch.get_num_threads() >= 1


def test_functionalize_removes_mutation_but_keeps_the_result():
    out = topic.functionalize_demo(remove="mutations")
    assert out["add_ in the program before / after"] == (True, False)
    assert out["view_copy in the program after"] is False and out["same result"] is True
    # The caller still sees the input mutation.
    assert torch.equal(out["input after functionalize(mutates_input)(zeros)"], torch.ones(2))
    views = topic.functionalize_demo(remove="mutations_and_views")
    assert views["view_copy in the program after"] is True and views["same result"] is True


def test_batch_norm_patch():
    out = topic.batch_norm_under_vmap()
    assert "running_mean or running_var" in out["vmap over a model with BatchNorm"]
    assert out["running_mean after the patch"] is None
    assert out["track_running_stats after the patch"] is False
    assert out["vmap output shape"] == (5, 6, 4)
    assert out["equals a loop over the groups"] is True


def test_limits_report_the_real_errors():
    out = topic.limits()
    errors = out["errors"]
    assert "data-dependent control flow" in errors["data-dependent control flow under vmap"]
    assert ".item()" in errors[".item() under vmap"]
    assert "inplace arithmetic" in errors["in-place write into a captured tensor under vmap"]
    assert "mutate a captured Tensor" in errors["the same under grad"]
    assert "dynamic shape" in errors["an operation with a data-dependent output shape"]
    assert torch.equal(out["torch.where instead of if"], torch.tensor([1.0, 2.0, 3.0]))
    assert out["repr inside vmap"] == "BatchedTensor"
    assert out["debug_unwrap inside vmap"] == "tensor([-1.,  2., -3.])"


def test_rearrange_shapes():
    rows = topic.rearrange_demo(patch=2)
    assert [r["output shape"] for r in rows] == [
        (2, 3, 4, 6),
        (2, 72),
        (8, 6, 3),
        (2, 2, 3, 12),
        True,
    ]
    assert "does not evenly fit" in topic.rearrange_demo(patch=3)[3]["output shape"]
