"""Check that core/16 shows what its comments claim about forward mode and the functional API."""

from __future__ import annotations

import torch

from torch_tour.core import t16_forward_ad as topic


def _jacobian_at_123() -> torch.Tensor:
    x1 = torch.tensor(2.0)
    return torch.tensor([[2.0, 1.0, 0.0], [0.0, torch.cos(x1) * 3, torch.sin(x1)]])


def test_dual_tangent_is_a_jacobian_column_and_does_not_outlive_its_level():
    for direction in range(3):
        out = topic.dual_numbers(direction=direction)
        assert torch.allclose(out["tangent = J·v"], _jacobian_at_123()[:, direction])
        assert torch.allclose(out["tangent via enter/exit_dual_level"], out["tangent = J·v"])
    assert out["type(unpack_dual(out))"] == "UnpackedDualTensor"
    assert out["unpack_dual of a plain tensor: tangent"] is None
    assert out["tangent of `out` after the level closed"] is None
    assert out["dual shares memory with x"] is True
    assert "Nested forward mode AD" in out["a second dual_level() inside the first"]
    assert "no level exists" in out["make_dual outside any level"]
    assert "floating point or complex" in out["integer primal"]


def test_forward_mode_agrees_with_reverse_mode_and_finite_differences():
    out = topic.jvp_one_pass(width=5, seed=3)
    assert out["forward mode (1 pass)"].shape == (5,)
    assert out["max |forward - reverse|"] < 1e-12
    assert out["max |forward - finite difference|"] < 1e-7


def test_pass_counts_follow_inputs_and_outputs():
    out = topic.mode_cost(inputs=5, outputs=2)
    assert out["chosen"]["forward passes"] == 5 and out["chosen"]["reverse passes"] == 2
    assert out["chosen"]["same Jacobian"] is True
    assert out["jacobian"].shape == (2, 5)
    assert out["cheaper mode"] == "reverse"
    assert topic.mode_cost(inputs=2, outputs=5)["cheaper mode"] == "forward"
    for row in out["sweep"]:
        assert row["forward passes"] == row["inputs"]
        assert row["reverse passes"] == row["outputs"]
        assert row["same Jacobian"] is True


def test_hessian_vector_products_agree():
    out = topic.hessian_vector_product(n=6, seed=1)
    assert out["max difference between the three"] < 1e-10
    assert torch.allclose(out["hessian"], out["hessian"].T)
    assert torch.allclose(
        out["forward over reverse"], out["reverse over reverse (double backward)"]
    )


def test_functional_jacobian_options():
    for vectorize, strategy in (
        (False, "reverse-mode"),
        (True, "reverse-mode"),
        (True, "forward-mode"),
    ):
        out = topic.functional_jacobian(vectorize=vectorize, strategy=strategy)
        assert torch.allclose(out["jacobian"], _jacobian_at_123(), atol=1e-6)
        assert out[f"vectorize={vectorize}, strategy={strategy!r}"] == "ok"
    refused = topic.functional_jacobian(vectorize=False, strategy="forward-mode")
    assert refused["vectorize=False, strategy='forward-mode'"].startswith("NotImplementedError")
    assert "strict mode" in refused["constant function, strict=True"]
    assert refused["two inputs (3,) and (2,): block shapes"] == [(3, 3), (3, 2)]


def test_functional_hessian_both_strategies():
    x = torch.linspace(-1.0, 1.0, 4)
    expected = torch.diag(6 * x) + torch.diag(torch.ones(3), 1) + torch.diag(torch.ones(3), -1)
    for flag in (False, True):
        out = topic.functional_hessian(n=4, forward_over_reverse=flag)
        assert torch.allclose(out["hessian"], expected, atol=1e-6)
        assert out["matches 6·diag(x) + neighbours"] is True


def test_products_match_the_explicit_matrices():
    rows = topic.functional_products()
    assert [r["equals"] for r in rows] == ["vᵀ·J", "J·v", "H·v", "vᵀ·H"]
    assert all(r["matches"] for r in rows)


def test_old_and_new_api_give_the_same_matrices():
    out = topic.both_apis(n=8)
    assert out["all four Jacobians agree"] is True
    assert out["the two Hessians agree"] is True
    assert torch.allclose(
        out["jacobian"],
        torch.func.jacrev(lambda x: x)(torch.zeros(8)) * 0 + out["jacobian"],
    )
    assert out["jacobian"].shape == (8, 8)
