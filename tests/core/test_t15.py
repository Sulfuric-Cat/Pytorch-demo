"""Check that core/15 shows what its comments claim about custom Functions and gradcheck."""

from __future__ import annotations

import torch

from torch_tour.core import t15_custom_function as topic


def test_custom_backward_matches_builtin_and_skips_unneeded_gradients():
    out = topic.function_anatomy(k=0.5)
    assert torch.allclose(out["gradient from our backward"], out["gradient of torch.exp(k * x)"])
    assert out["ctx.needs_input_grad for (x, scale)"] == (True, False)
    assert out["ctx is a BackwardCFunction and a FunctionCtx"] == (True, True)
    assert out["y.grad_fn"] == out["type(ctx) in forward"] == "ScaledExpBackward"
    # Only w requires grad, so backward must not have computed the others.
    assert out["Affine(data, w, frozen_b): gradients computed"] == ["w"]


def test_straight_through_learns_where_round_cannot():
    out = topic.straight_through(levels=4, steps=60, lr=0.2)
    assert set(out["curves"]["backward with STE"]) == {1.0}
    assert set(out["curves"]["backward of torch.round"]) == {0.0}
    assert out["final p with torch.round"] == out["paths"]["torch.round"][0]
    quantised = round(out["final p with STE"] * 4) / 4
    # The quantised value ends on one of the two levels next to the target.
    assert abs(quantised - out["target"]) <= 0.25
    assert abs(out["final p with STE"] - 0.1) > 0.5


def test_clip_grad_is_identity_forward_and_clamps_backward():
    out = topic.clipped_gradient(limit=0.5)
    assert out["forward is the identity"] is True
    assert out["largest |gradient| after clipping"] == 0.5
    x = torch.tensor(out["x"])
    clipped = torch.tensor(out["curves"]["with ClipGrad(limit=0.5)"])
    assert torch.allclose(clipped, x.clamp(-0.5, 0.5))


def test_output_marks():
    out = topic.output_marks()
    assert out["Sort: values.requires_grad, index.requires_grad"] == (True, False)
    assert torch.equal(
        out["Sort: gradient routed back through the permutation"],
        torch.tensor([100.0, 1.0, 10.0]),
    )
    assert out["grads seen by backward, materialize_grads=True"][1] == "[0.0, 0.0]"
    assert out["grads seen by backward, materialize_grads=False"][1] == "None"
    assert out["set_output_grad_dtype(float32): backward received"] == "torch.float32"
    assert out["... while the input and its gradient are"] == "torch.float64"


def test_mark_dirty_rewrites_history_and_enables_the_check():
    out = topic.inplace_function()
    assert out["with mark_dirty"] == {
        "output is the input object": True,
        "grad_fn of the modified tensor": "AddOneBackward",
    }
    assert out["without mark_dirty"]["grad_fn of the modified tensor"] == "CloneBackward0"
    assert (
        "modified by an inplace operation"
        in out["mark_dirty lets the engine catch a stale saved tensor"]
    )
    assert "leaf Variable" in out["in-place on a leaf that requires grad"]


def test_double_backward_right_wrong_and_refused():
    out = topic.double_backward()
    exact = out["exact d/dx (dy/dx)²"]
    assert torch.allclose(exact, torch.tensor([360.0, 184320.0], dtype=torch.float64))
    assert torch.allclose(out["differentiable backward"], exact)
    assert not torch.allclose(out["backward through NumPy (no error, wrong)"], exact)
    assert "once_differentiable" in out["the same with @once_differentiable"]
    assert out["gradgradcheck(Cube)"] is True
    assert out["gradgradcheck(CubeNumpy, raise_exception=False)"] is False


def test_transform_support_and_its_error_messages():
    out = topic.transforms_support()
    errors = out["errors"]
    assert "setup_context" in errors["torch.func.vmap over a Function with forward(ctx, ...)"]
    assert "generate_vmap_rule=True" in errors["vmap with neither generate_vmap_rule nor vmap"]
    assert "jvp" in errors["forward mode without a jvp staticmethod"]
    expected = torch.tensor([3.0, 12.0], dtype=torch.float64)
    assert torch.equal(out["forward-mode tangent through Cube.jvp"], expected)
    assert torch.equal(out["torch.func.jvp(Cube.apply, ...)"], expected)
    assert torch.equal(out["vmap(grad(Cube.apply)) with generate_vmap_rule"], expected)
    assert torch.equal(
        out["vmap(CubeManualVmap.apply)(3x2 batch)"],
        torch.arange(6.0, dtype=torch.float64).reshape(3, 2) ** 3,
    )
    assert out["what the vmap staticmethod was told"] == "batch_size=3, in_dims=(0,)"


def test_grad_buffers_give_the_same_gradient_in_both_orders():
    out = topic.grad_buffers()
    assert torch.equal(out["x.grad, other use built first"], torch.tensor([7.0, 7.0]))
    assert torch.equal(out["x.grad, Double built first"], torch.tensor([7.0, 7.0]))
    # Both paths of the backward were exercised.
    assert any("no buffer" in line for line in out["what backward saw"])
    assert any("added in place" in line for line in out["what backward saw"])
    assert "backward()" in out["reading the buffers outside backward"]


def test_function_class_relations():
    rows = {r["class"]: r["observed"] for r in topic.function_classes()}
    assert rows["Function"].endswith("True")
    assert rows["BackwardCFunction"].endswith("True")
    assert rows["FunctionCtx"].endswith("True")
    assert "[2.0, 2.0]" in rows["InplaceFunction"]
    assert "Error" in rows["NestedIOFunction"]


def test_gradcheck_passes_and_reports_both_jacobians_on_failure():
    out = topic.gradcheck_pass_and_fail(wrong_factor=2.0, n=3)
    assert out["gradcheck(correct)"] is True and out["gradgradcheck(correct)"] is True
    assert out["gradcheck(wrong, raise_exception=False)"] is False
    message = out["gradcheck(wrong)"]
    assert message.startswith("GradcheckError: Jacobian mismatch")
    assert "numerical:" in message and "analytical:" in message
    x = torch.linspace(0.5, 1.5, 3, dtype=torch.float64)
    assert torch.allclose(out["numerical"], torch.diag(3 * x**2), atol=1e-6)
    assert torch.allclose(out["analytical"], torch.diag(2 * x**2))
    # With the right factor the "wrong" function is right and the check passes.
    assert topic.gradcheck_pass_and_fail(wrong_factor=3.0)["gradcheck(wrong)"] == "no error"


def test_float32_finite_differences_miss_the_tolerance():
    out = topic.gradcheck_precision(point=1.5)
    at_default = out["eps"].index(1e-6)
    assert out["relative error"]["float64"][at_default] < 1e-8
    assert out["relative error"]["float32"][at_default] > 1e-3
    assert out["gradcheck(correct Exp, float32 input)"] is False
    assert out["gradcheck(correct Exp, float64 input)"] is True
    assert "double precision" in out["its warning"]
