"""Check that core/26 shows what its comments claim about torch.optim."""

from __future__ import annotations

import pytest
import torch

from torch_tour.core import t26_optimizers as topic


def test_race_covers_every_algorithm_and_descends():
    race = topic.optimizer_race(surface="bowl", steps=40)
    classes = {cls.__name__ for cls, _, _ in topic.race_table().values()}
    assert classes == set(topic._ALGORITHMS)
    for name, run in race["runs"].items():
        assert run["diverged at step"] is None, name
        assert run["loss"][-1] < run["loss"][0], name
        assert tuple(run["path"].shape) == (41, 2)
    # LBFGS evaluates the closure more than once per step; the others exactly once.
    assert race["runs"]["LBFGS"]["function evaluations"] > 40
    assert race["runs"]["Adam"]["function evaluations"] == 40


def test_sgd_diverges_beyond_the_stability_limit_and_not_below():
    # condition 20 gives a limit of 2 / 20 = 0.1 for plain SGD on the bowl.
    stable = topic.knobs(condition=20.0, lr=0.09, steps=80)
    unstable = topic.knobs(condition=20.0, lr=0.12, steps=80)
    assert stable["SGD stability limit on the bowl (2 / condition)"] == pytest.approx(0.1)
    assert stable["runs"]["SGD"]["diverged at step"] is None
    assert unstable["runs"]["SGD"]["diverged at step"] is not None


def test_sparse_adam_with_a_full_sparse_gradient_follows_adam():
    race = topic.optimizer_race(surface="bowl", steps=20, algorithms=("Adam", "SparseAdam"))
    assert torch.allclose(
        race["runs"]["Adam"]["path"], race["runs"]["SparseAdam"]["path"], atol=1e-4
    )


def test_muon_takes_matrices_only_and_flattens_singular_values():
    out = topic.muon_and_adafactor()
    assert out["Muon accepts shape (4, 8)"] is True
    assert str(out["Muon accepts shape (8,)"]).startswith("no:")
    assert str(out["Muon accepts shape (4, 2, 3, 3)"]).startswith("no:")
    gradient = out["singular values of the gradient"]
    update = out["singular values of Muon's update"]
    assert gradient.max() / gradient.min() > 50
    assert update.max() / update.min() < 3
    assert float(update.min()) > 0.4 and float(update.max()) < 1.6


def test_adafactor_state_is_factored():
    out = topic.muon_and_adafactor(rows=64, cols=32)
    assert out["Adafactor state for the matrix"] == {
        "step": (),
        "row_var": (64, 1),
        "col_var": (1, 32),
    }
    assert out["Adafactor state for the vector"] == {"step": (), "variance": (32,)}
    assert out["numbers stored: Adafactor"] < out["numbers stored: Adam"] / 10


def test_base_class_facts():
    out = topic.base_class()
    assert out["state entries before the first step"] == 0
    assert out["state entries after the first step"] == 4
    assert out["grad after zero_grad()"] is None
    assert out["grad after zero_grad(set_to_none=False)"] == 0.0
    assert out["state_dict param ids"] == [[0, 1], [2, 3]]
    assert out["lrs after load_state_dict"] == [0.1, 0.01]
    assert out["momentum buffer restored"] is True


def test_only_decayed_groups_shrink_and_by_the_predicted_factor():
    rows = topic.per_parameter_options(lr=0.1, head_lr=0.01, weight_decay=0.5, steps=10)
    for row in rows:
        assert row["norm after / before"] == pytest.approx(row["expected (1 - lr*wd)^steps"])
        if row["parameter"].endswith("bias") or row["parameter"].startswith("1."):
            assert row["weight_decay"] == 0.0 and row["norm after / before"] == 1.0
    by_name = {row["parameter"]: row for row in rows}
    assert by_name["0.weight"]["lr"] == 0.1 and by_name["2.weight"]["lr"] == 0.01


def test_lbfgs_needs_many_closure_calls_and_solves_rosenbrock():
    out = topic.closure_lbfgs(outer_steps=8, max_iter=10)
    assert out["LBFGS"][0]["closure calls so far"] > 1
    assert out["LBFGS"][-1]["loss"] < 1e-6
    assert out["LBFGS"][-1]["loss"] < out["Adam loss after the same number of gradient evaluations"]
    assert "parameter groups" in out["LBFGS with two parameter groups"]


def test_hooks_fire_in_order_and_are_removed():
    out = topic.step_hooks()
    assert out["order of calls"] == [
        "global pre-step",
        "instance pre-step",
        "instance post-step",
        "global post-step",
        "state_dict pre",
        "state_dict post",
        "load_state_dict pre",
        "load_state_dict post",
    ]
    assert "format_version" in out["keys of the saved state"]
    assert out["closure calls"] == 1
    assert out["log entries after removing the hooks"] == 0
    # p = [1, 2], lr 0.1, gradient 2p: the first update is 0.1 * [2, 4].
    assert out["update norm measured by the hooks"][0] == pytest.approx(0.2 * 5**0.5)


def test_no_global_step_hook_is_left_behind():
    from torch.optim import optimizer as optimizer_module

    before = len(optimizer_module._global_optimizer_pre_hooks)
    topic.step_hooks()
    assert len(optimizer_module._global_optimizer_pre_hooks) == before


def test_implementations_agree():
    out = topic.implementations()
    rows = {row["algorithm"]: row for row in out["flags"]}
    assert {name for name, row in rows.items() if row["fused"]} == {
        "Adagrad",
        "Adam",
        "AdamW",
        "SGD",
    }
    assert not rows["Muon"]["foreach"] and not rows["LBFGS"]["foreach"]
    for name, row in rows.items():
        for key in ("max |foreach - for-loop|", "max |fused - for-loop|"):
            if key in row:
                assert row[key] < 1e-5, (name, key)
    assert out["maximize: 1.0 after one step on x**2"] == {
        "maximize=True": pytest.approx(1.2),
        "maximize=False": pytest.approx(0.8),
    }
    assert out["differentiable: d(loss after the step) / d(lr)"] == pytest.approx(-16.0)
    if not torch.accelerator.is_available():
        assert out["capturable=True"].startswith("refused on cpu")


def test_adam_ignores_the_size_of_weight_decay_and_adamw_does_not():
    out = topic.adam_vs_adamw(lr=0.01, weight_decay=0.1, steps=50)
    final = out["final"]
    assert final["Adam, weight_decay=0.1"] == pytest.approx(
        final["Adam, weight_decay=0.001"], abs=1e-3
    )
    assert final["AdamW, weight_decay=0.1"] == pytest.approx(
        out["AdamW closed form (1 - lr*wd)^steps"], abs=1e-5
    )
    assert final["AdamW, weight_decay=0.001"] > 0.999
    assert out["Adam(decoupled_weight_decay=True) equals AdamW"] is True
    assert out["max |Adam - AdamW| on a real problem"] > 1e-3


def test_every_functional_optimizer_matches_its_class():
    out = topic.functional_api()
    names = {row["functional"].rsplit(".", 1)[1] for row in out["rows"]}
    assert names == set(torch.optim.functional.__all__)
    for row in out["rows"]:
        assert row["max |class - functional| after step 2"] < 1e-6, row["functional"]


def test_bf16_state_is_cuda_only_and_accounted_for():
    out = topic.adamw_bf16_state()
    assert out["weights moved"] is True and out["step counter"] == 1.0
    assert out["bytes: two bfloat16 moment buffers"] * 2 == out["bytes: two float32 moment buffers"]
    if out["device"] == "cpu":
        assert out["moment dtype used"] == "float32"
        assert out["BF16 moments with FP32 weights"].startswith("refused on cpu")


def test_swap_in_leaves_the_live_optimizer_alone():
    out = topic.swap_in_state()
    assert out["inside: optimizer holds the swapped-in tensor"] is True
    assert out["live parameters unchanged"] is True
    assert out["after: optimizer holds the model's weight again"] is True
    assert torch.allclose(out["shadow weight after the step"], torch.full((1, 2), 4.81))
    assert torch.allclose(out["shadow momentum buffer"], torch.full((1, 2), 1.9))
    assert torch.equal(out["live momentum buffer unchanged"], torch.ones(1, 2))


def test_sparse_adam_touches_only_the_rows_of_the_batch():
    out = topic.sparse_adam()
    assert out["SparseAdam: gradient layout"] == "torch.sparse_coo"
    assert out["sparse gradient rows"] == [1, 3, 7]
    assert out["SparseAdam: rows moved by step 2"] == [2]
    assert out["Adam: rows moved by step 2"] == [1, 2, 3, 7]
