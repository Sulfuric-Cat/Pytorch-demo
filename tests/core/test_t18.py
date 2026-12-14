"""Check that core/18 shows what its comments claim about gradient checkpointing."""

from __future__ import annotations

import pytest
import torch

from torch_tour.core import t18_checkpoint as topic
from torch_tour.env import missing


def test_checkpoint_runs_the_function_twice_and_keeps_the_gradient():
    out = topic.checkpoint_basics()
    assert out["function executions after forward"] == 1
    assert out["function executions after backward"] == 2
    assert out["gradients identical to the plain run"] is True
    assert (
        "use_reentrant parameter should be passed explicitly"
        in out["warning when use_reentrant is omitted"]
    )
    # Omitted means reentrant: no graph when the input does not require grad.
    assert out["output.requires_grad when it is omitted"] is False
    assert out["output.requires_grad with use_reentrant=False"] is True


def test_segments_trade_memory_for_layer_executions():
    out = topic.segment_sweep(segments=4, depth=16, width=8, batch=4)
    rows = {r["segments"]: r for r in out["rows"]}
    assert out["gradients identical for every segment count"] is True
    assert rows[0]["activations held"] == 16 and rows[0]["of which recomputed"] == 0
    # One segment: the last segment is never checkpointed, so nothing changes.
    assert rows[1]["activations held"] == 16 and rows[1]["layer executions"] == 16
    # (segments - 1) segment inputs plus the activations of the last segment.
    assert rows[2]["activations held"] == 1 + 8
    assert rows[4]["activations held"] == 3 + 4
    assert rows[16]["activations held"] == 16
    assert rows[4]["activations held"] == min(r["activations held"] for r in out["rows"])
    # Every layer outside the last segment runs a second time.
    assert rows[2]["layer executions"] == 16 + 8
    assert rows[4]["layer executions"] == 16 + 12
    assert rows[16]["layer executions"] == 16 + 15
    assert all(r["alive after backward"] == 0 for r in out["rows"])
    assert out["chosen"]["segments"] == 4
    assert out["expected held = (segments - 1) + layers in the last segment"] == 7
    assert out["bytes per activation"] == 4 * 8 * 4


@pytest.mark.parametrize("segments", [0, 3, 5])
def test_held_activations_follow_the_formula_for_uneven_segments(segments):
    out = topic.segment_sweep(segments=segments, depth=16, width=8, batch=4)
    expected = out["expected held = (segments - 1) + layers in the last segment"]
    assert out["chosen"]["activations held"] == expected


def test_early_stop_cuts_the_recomputation_short():
    out = topic.early_stop()
    assert out["lines reached during recomputation (default)"] == ["exp", "sin"]
    everything = ["exp", "sin", "times two", "return"]
    assert out["with early_stop=False"] == everything
    assert out["under set_checkpoint_early_stop(False)"] == everything


def test_determinism_check_sees_shapes_but_not_values():
    out = topic.recompute_mismatch(debug=False)
    assert out["different shape"].startswith("CheckpointError")
    assert "different metadata" in out["different shape"]
    assert out["message lists the operators of both runs"] is False
    assert out["different values, same shape"] == "no error"
    assert out["gradient is right in that case"] is False
    verbose = topic.recompute_mismatch(debug=True, lines=5)
    assert verbose["message lists the operators of both runs"] is True
    assert verbose["lines in the full message"] > out["lines in the full message"]
    assert len(verbose["different shape"].splitlines()) == 5


def test_selective_checkpointing_skips_the_saved_operator():
    out = topic.selective_checkpointing(save="exp")
    assert [line.split(" ")[0] for line in out["policy was asked about"]] == [
        "aten::exp",
        "aten::sin",
        "aten::exp",
        "aten::cos",
    ]
    assert out["exp/sin/cos calls during backward, plain checkpoint"].count("exp") == 2
    assert "exp" not in out["... with MUST_SAVE for exp"]
    assert out["... with the list shorthand"] == out["... with MUST_SAVE for exp"]
    assert out["operator calls the policy avoided"] == 2
    assert out["gradients equal the uncheckpointed ones"] is True
    assert "has been mutated" in out["mutating a cached tensor"]
    assert "MUST_SAVE" in out["policies"] and "PREFER_RECOMPUTE" in out["policies"]
    assert topic.selective_checkpointing(save="nothing")["operator calls the policy avoided"] == 0
    assert topic.selective_checkpointing(save="sin")["operator calls the policy avoided"] == 1


def test_graph_exec_group_recomputes_once():
    out = topic.graph_exec_group()
    assert out["recomputations, two separate backward calls"] == 2
    assert out["recomputations inside one GraphExecGroup"] == 1
    assert out["same gradients"] is True
    assert "already unpacked once" in out["calls that need the same saved tensor"]


def test_pitfalls_are_real():
    out = topic.pitfalls()
    inputs = out["inputs that do not require grad"]
    assert "Gradients will be None" in inputs["reentrant: warning"]
    assert inputs["reentrant: output.requires_grad"] is False
    assert inputs["non-reentrant: output.requires_grad"] is True
    assert "use_reentrant=True" in inputs["reentrant with torch.autograd.grad"]
    randomness = out["randomness"]
    assert randomness["preserve_rng_state=True: gradient matches the forward mask"] is True
    assert randomness["preserve_rng_state=False: gradient matches the forward mask"] is False
    effects = out["side effects"]
    assert effects["(function calls, BatchNorm batches tracked) after forward"] == (1, 1)
    assert effects["after backward"] == (2, 2)


def test_budget_context_refuses_eager_mode():
    message = topic._error(
        lambda: torch.autograd.graph.region_activation_memory_budget(0.5).__enter__()
    )
    assert "torch.compile" in message


@pytest.mark.timeout(600)
def test_compiled_budget_saves_fewer_activations():
    gap = missing("inductor")
    if gap is not None:
        pytest.skip(gap.reason)
    out = topic.compiled_memory_budget(depth=3, budgets=(1.0, 0.0))
    rows = {r["budget"]: r for r in out["rows"]}
    assert rows[1.0]["activations saved"] == 3
    assert rows[0.0]["activations saved"] < rows[1.0]["activations saved"]
    assert out["gradients identical for every budget"] is True
