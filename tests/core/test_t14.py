"""Check that core/14 shows what its comments claim about the autograd engine."""

from __future__ import annotations

import math

import torch

from torch_tour.core import t14_autograd as topic
from torch_tour.viz import autograd as viz_autograd


def test_backward_fills_grad_and_grad_does_not():
    out = topic.backward_and_grad(a=2.0, b=3.0)
    assert out["f().backward():  x.grad, y.grad"] == (12.0, 5.0)
    assert out["autograd.backward(f(), inputs=[x]):  x.grad, y.grad"] == (12.0, None)
    assert out["autograd.grad(f(), [x, y])"] == (12.0, 5.0)
    assert out["... and .grad afterwards"] == (None, None)
    # d(xy) + 10 d(x+y): (y + 10, x + 10)
    assert out["backward([x*y, x+y], grad_tensors=[1, 10]):  x.grad, y.grad"] == (13.0, 12.0)


def test_grad_options_and_their_errors():
    out = topic.grad_options(n=4)
    errors = out["errors"]
    assert "retain_graph=True" in errors["second grad() on the same graph"]
    assert "allow_unused=True" in errors["input that the output does not depend on"]
    assert "scalar outputs" in errors["non-scalar output without grad_outputs"]
    assert out["allow_unused=True"] is None
    assert out["allow_unused=True, materialize_grads=True"].item() == 0.0
    x = torch.arange(1.0, 5)
    expected = torch.autograd.functional.jacobian(lambda t: t * t.roll(1), x)
    assert torch.equal(out["jacobian"], expected)
    assert torch.equal(out["grad_outputs = one-hot(0) gives Jacobian row 0"], expected[0])


def test_graph_walk_finds_leaves_shared_nodes_and_saved_tensors():
    linear = topic.graph_walk("mse of a linear layer")
    assert sorted(n["leaf"] for n in linear["nodes"] if n["leaf"]) == ["b (3)", "w (3x2)"]
    shared = topic.graph_walk("shared subexpression")
    exp_id = next(n["id"] for n in shared["nodes"] if n["name"] == "ExpBackward0")
    # exp(a) is used twice: one node, two outgoing edges.
    assert sum(1 for src, _ in shared["edges"] if src == exp_id) == 2
    assert sum(1 for n in shared["nodes"] if n["name"] == "ExpBackward0") == 1
    exp_node = next(n for n in shared["nodes"] if n["name"] == "ExpBackward0")
    assert "result" in exp_node["saved"]
    text = viz_autograd.graph_mermaid(shared["nodes"], shared["edges"])
    assert text.startswith("flowchart BT") and "saves result" in text
    # The detached branch contributes no path to `a`.
    detached = topic.graph_walk("branch with detach")
    a_id = next(n["id"] for n in detached["nodes"] if n["leaf"].startswith("a "))
    assert sum(1 for src, _ in detached["edges"] if src == a_id) == 1


def test_only_leaves_and_retained_tensors_keep_grad():
    out = topic.leaf_and_nonleaf()
    rows = {r["tensor"]: r for r in out["rows"]}
    assert rows["w (requires_grad=True)"][".grad after backward"] is not None
    assert rows["hidden = w * data"][".grad after backward"] is None
    assert rows["kept = hidden * 2, retain_grad()"]["retains_grad"] is True
    assert rows["kept = hidden * 2, retain_grad()"][".grad after backward"] is not None
    assert (
        rows["cut = kept.detach()"]["is_leaf"] and not rows["cut = kept.detach()"]["requires_grad"]
    )
    assert out["facts"]["... after detach_()"] == (True, False)
    assert "floating point" in out["errors"]["integer tensor .requires_grad_()"]


def test_accumulation_and_both_ways_of_zeroing():
    none = topic.accumulation_and_zeroing(repeats=3, set_to_none=True)
    assert none["weight.grad after each backward"] == [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]
    assert none["later passes add into the same grad tensor"] is True
    assert none["model.zero_grad(set_to_none=True) leaves weight.grad"] is None
    # A None gradient makes the optimizer skip the parameter entirely.
    assert none["optimizer.step() right after that still moves the weights"] is False
    zero = topic.accumulation_and_zeroing(repeats=1, set_to_none=False)
    assert zero["model.zero_grad(set_to_none=False) leaves weight.grad"] == [0.0, 0.0]
    assert zero["optimizer.step() right after that still moves the weights"] is True


def test_grad_layout_follows_the_parameter_by_default():
    out = topic.gradient_layout()
    assert out["p.grad.stride() by default"] == out["p.stride()"]
    assert out["p.grad.stride() under enforce_grad_layout_policy(False)"] != out["p.stride()"]
    assert out["the values are the same either way"] is True


def test_higher_order_matches_the_analytic_derivatives():
    out = topic.higher_order(order=3, points=21, span=2.0)
    x = torch.tensor(out["x"], dtype=torch.float64)
    t = torch.tanh(x)
    d1 = 1 - t**2
    d2 = -2 * t * d1
    d3 = -2 * d1 * d1 + 4 * t * t * d1
    for name, expected in (("derivative 1", d1), ("derivative 2", d2), ("derivative 3", d3)):
        assert torch.allclose(torch.tensor(out["curves"][name], dtype=torch.float64), expected)
    assert out["gradient without create_graph requires grad"] is False


def test_grad_modes_table_and_no_state_leak():
    rows = {r["mode"]: r for r in topic.grad_modes()}
    assert rows["no_grad()"]["result.requires_grad"] is False
    assert rows["no_grad()"]["result.is_inference()"] is False
    assert rows["no_grad() > enable_grad()"]["result.requires_grad"] is True
    assert rows["inference_mode()"]["result.is_inference()"] is True
    # enable_grad does not undo inference mode.
    assert rows["inference_mode() > enable_grad()"]["is_grad_enabled()"] is True
    assert rows["inference_mode() > enable_grad()"]["result.requires_grad"] is False
    assert rows["inference_mode() > inference_mode(False)"]["result.requires_grad"] is True
    assert torch.is_grad_enabled() and not torch.is_inference_mode_enabled()


def test_inference_tensor_refusals():
    out = topic.inference_tensor_limits()
    errors = out["errors"]
    assert "cannot be saved for backward" in errors["use in a recorded operation: (w * frozen)"]
    assert "Inplace update to inference tensor" in next(
        v for k, v in errors.items() if k.startswith("in-place")
    )
    assert "version counter" in errors["frozen._version"]
    assert out["frozen.clone().is_inference()"] is False
    assert out["a no_grad result is an inference tensor"] is False


def test_tensor_hooks_order_and_effect():
    out = topic.tensor_hooks(scale=10.0)
    log = out["order of calls"]
    assert [line.split(":")[0] for line in log] == [
        "hook on h",
        "hook on w",
        "post-accumulate hook on w",
    ]
    assert torch.equal(out["w.grad with the hook"], torch.full((3,), 20.0))
    assert torch.equal(out["w.grad on a fresh graph, hooks removed"], torch.full((3,), 2.0))


def test_node_hooks_edges_and_callbacks():
    out = topic.node_hooks()
    log = out["log"]
    assert log[0].startswith("prehook MulBackward0") and log[1].startswith("hook MulBackward0")
    # grad w.r.t. an edge does not compute the other input of the product.
    assert log[1].endswith("None]")
    assert log[-1] == "queue_callback: backward finished"
    assert torch.equal(out["gradient at the edge (dloss/db = a)"], torch.tensor([1.0, 2.0]))
    # MSVC's demangled C++ names carry a "struct " prefix.
    seen = [name.removeprefix("struct ") for name in out["nodes seen by node_creation_hook"]]
    assert seen == [
        "torch::autograd::AccumulateGrad",
        "MulBackward0",
        "ExpBackward0",
        "SumBackward0",
    ]
    assert "during backward" in out["queue_callback outside backward"]


def test_saved_tensors_hooks_count_and_compress():
    half = topic.saved_tensors(rows=64, cols=32, half=True)
    assert half["bytes held for backward"] * 2 == half["bytes if kept as float32"]
    assert 0 < half["max gradient error from packing"] < 0.01 * half["max |gradient|"]
    full = topic.saved_tensors(rows=64, cols=32, half=False)
    assert full["max gradient error from packing"] == 0.0
    assert full["save_on_cpu gives the exact gradient"] is True
    assert "disabled here" in full["entering hooks where they are disabled"]


def test_inplace_error_is_the_real_one():
    out = topic.inplace_and_versions()
    assert out["versions"] == {"b._version after exp": 0, "b._version after b.add_(1)": 1}
    message = out["backward after overwriting a saved tensor"]
    assert "modified by an inplace operation" in message
    assert "output 0 of Exp" in message and "is at version 1; expected version 0" in message
    assert out["in-place on a tensor no node saved"] == "no error"
    assert "modified by an inplace operation" in out["in-place through .detach()"]
    assert "leaf Variable" in out["in-place on a leaf that requires grad"]
    assert out["zeros(2)._version after increment_version"] == 1
    assert torch.equal(
        out["gradient under allow_mutation_on_saved_tensors (2a)"], torch.tensor([2.0, 4.0, 6.0])
    )


def test_anomaly_detection_names_the_function_and_is_switched_off_again():
    out = topic.anomaly_detection(check_nan=True)
    assert math.isnan(out["gradient without anomaly mode"][0].item())
    assert "SqrtBackward0" in out["backward under detect_anomaly(check_nan=True)"]
    assert out["traceback names this demo"] is True
    assert not torch.is_anomaly_enabled() and torch.is_anomaly_check_nan_enabled()
    assert torch.equal(out["gradient of the fixed expression"], torch.tensor([0.0, 0.25]))
    relaxed = topic.anomaly_detection(check_nan=False)
    assert relaxed["backward under detect_anomaly(check_nan=False)"] == "no error"


def test_multithreading_switch_is_restored():
    out = topic.multithreading()
    assert out["inside set_multithreading_enabled(False)"] is False
    assert out["restored afterwards"] is True and torch.autograd.is_multithreading_enabled()


def test_gradient_flow_obeys_the_chain_rule():
    out = topic.gradient_flow(w=1.5, x=2.0, b=-1.0, target=0.5)
    nodes = {n["name"]: n for n in out["nodes"]}
    a = math.tanh(1.5 * 2.0 - 1.0)
    d_loss_d_a = 2 * (a - 0.5)
    d_loss_d_z = d_loss_d_a * (1 - a * a)
    assert math.isclose(nodes["a = tanh(z)"]["grad"], d_loss_d_a, rel_tol=1e-5)
    assert math.isclose(nodes["z = w·x + b"]["grad"], d_loss_d_z, rel_tol=1e-5)
    assert math.isclose(nodes["w"]["grad"], d_loss_d_z * 2.0, rel_tol=1e-5)
    assert math.isclose(nodes["x"]["grad"], d_loss_d_z * 1.5, rel_tol=1e-5)
    assert ("w", "w·x") in out["edges"] and ("b", "z = w·x + b") in out["edges"]
    # The constant target has no node, so nothing points from it.
    assert all(src != "target" for src, _ in out["edges"])
    fig = viz_autograd.flow_figure(out["nodes"], out["edges"])
    assert len(fig.axes[0].patches) == len(out["nodes"]) + len(out["edges"])
