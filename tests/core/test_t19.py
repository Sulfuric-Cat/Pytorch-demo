"""Check that core/19 shows what its comments claim about modules, state dicts and hooks."""

from __future__ import annotations

import torch
from torch import nn

from torch_tour import viz
from torch_tour.core import t19_module as topic


def test_only_registered_tensors_are_tracked():
    rows = {row["attribute"]: row for row in topic.parameters_and_buffers()}
    assert rows["weight"]["in parameters()"] and rows["bias"]["in parameters()"]
    assert rows["running_mean"]["in buffers()"] and rows["running_mean"]["in state_dict()"]
    # nn.Buffer registers a buffer; a non-persistent buffer is moved but not saved.
    assert rows["steps"]["in buffers()"] and rows["steps"]["dtype after .double()"] == "int64"
    assert rows["cache"]["in buffers()"] and not rows["cache"]["in state_dict()"]
    forgotten = rows["forgotten"]
    assert not forgotten["in buffers()"] and not forgotten["in state_dict()"]
    assert forgotten["dtype after .double()"] == "float32"


def test_traversal_counts_and_paths():
    out = topic.module_traversal(hidden=8)
    assert out["named_children()"] == ["body", "norm", "head"]
    assert out["named_modules()"][0] == "(root)" and "body.1.linear" in out["named_modules()"]
    assert out["parameter count"] == (4 * 8 + 8) + (8 * 8 + 8) + 16 + (8 * 2 + 2)
    assert out["children after add_module / register_module"][-2:] == ["extra", "drop"]
    assert out["repr(Scaler(3))"] == "Scaler(features=3)"


def test_module_tree_rows_and_mermaid():
    rows = topic.module_tree(hidden=8, blocks=3)
    by_path = {row["path"]: row for row in rows}
    assert by_path["(root)"]["parameters in subtree"] == sum(r["own parameters"] for r in rows)
    assert by_path["body.2.linear"]["parent"] == "body.2"
    text = viz.nn.module_tree_mermaid(rows)
    assert text.startswith("flowchart TD") and text.count("-->") == len(rows) - 1


def test_load_state_dict_strict_and_assign():
    loose = topic.state_dict_roundtrip(strict=False)
    assert loose["missing_keys"] == ["head.bias"]
    assert loose["unexpected_keys"] == ["stray.weight"]
    assert loose["state_dict shares memory with the model"] is True
    assert loose["parameter aliases the checkpoint tensor"] is False
    strict = topic.state_dict_roundtrip(strict=True)
    assert "Error(s) in loading state_dict" in strict["error"]
    # The error is raised after the matching tensors were copied.
    assert strict["weights equal after load"] is True
    assert topic.state_dict_roundtrip(assign=True)["parameter aliases the checkpoint tensor"]
    assert loose["calls restored through set_extra_state"] == 2


def test_state_dict_hooks_rename_and_tag():
    out = topic.state_dict_hooks()
    assert "format_version" in out["keys produced with the post-hook"]
    assert out["keys after removing the hooks"] == ["weight", "bias"]
    assert torch.equal(
        out["weight after loading the old-style checkpoint"], torch.full((1, 2), 3.0)
    )
    assert out["events"][:3] == ["state_dict pre-hook", "state_dict post-hook", "load pre-hook"]


def test_modes_and_freezing():
    out = topic.modes_and_grad(p_drop=0.5)
    assert out["train(): two calls give the same output"] is False
    assert out["eval(): two calls give the same output"] is True
    assert out["eval(): output.requires_grad"] is True
    assert out["after eval(): flags"] == [False] * 4
    assert out["grad is None for frozen layer"] and out["after zero_grad(): grad"] is None
    assert out["after zero_grad(set_to_none=False): grad sum"] == 0.0


def test_conversion_flags_and_restore():
    out = topic.conversions()
    assert out["default: same Parameter object after all conversions"] is True
    assert out["overwrite flag: same Parameter object"] is False
    assert out["swap flag: same Parameter object"] is True
    assert out["num_batches_tracked dtype after the casts"] == "torch.int64"
    # The demo must put the process-wide flags back.
    assert torch.__future__.get_overwrite_module_params_on_conversion() is False
    assert torch.__future__.get_swap_module_params_on_conversion() is False


def test_containers_register_and_lists_do_not():
    rows = {row["stored as"]: row for row in topic.containers(layers=3)}
    assert rows["python list"]["parameters the parent sees"] == 0
    assert rows["nn.ModuleList"]["parameters the parent sees"] == 4 * 6
    assert rows["nn.ParameterDict"]["note"].endswith("Parameter")


def test_forward_hooks_change_and_skip():
    out = topic.forward_hooks()
    assert out["layer.forward(h) skips the hook: output is negative"] is True
    assert out["model(x): output was clamped by the hook"] is True
    assert out["hooks left after remove()"] == 0
    assert any("always_call hook ran" in line for line in out["log"])
    # With a non-zero scale the pre-hook rewrites the input, which shows downstream.
    assert (
        topic.forward_hooks(scale=3.0)["captured ReLU output mean"]
        != out["captured ReLU output mean"]
    )


def test_hooks_capture_vanishing_signal():
    small = topic.activation_and_gradient_capture(depth=6, activation="tanh", gain=0.5)
    assert len(small["layers"]) == 6
    # A gain below one shrinks the signal layer after layer...
    assert small["activation std"][-1] < small["activation std"][0] / 5
    # ...and the gradient on its way back to the first layer.
    assert small["gradient norm"][0] < small["gradient norm"][-1] / 5


def test_global_hooks_fire_and_are_removed():
    out = topic.global_hooks()
    assert out["call events"][0] == "forward-pre Sequential"
    assert "backward Linear" in out["call events"]
    assert "buffer BatchNorm1d.running_mean" in out["registration events"]
    assert out["events after the hooks were removed"] == 0
    assert len(nn.modules.module._global_forward_hooks) == 0


def test_lazy_modules_materialise():
    out = topic.lazy_modules(in_features=5, channels=2)
    assert out["before: type(weight)"] == "UninitializedParameter"
    assert out["after: type(layer)"] == "Linear" and out["after: weight.shape"] == (4, 5)
    assert out["LazyConv2d -> type, weight.shape"] == ("Conv2d", (8, 2, 3, 3))
    assert out["network: parameter shapes after one dry run"]["3.scale"] == (2,)


def test_module_tracker_and_aliases():
    out = topic.module_tracker()
    assert out["parents while body.1.linear ran"][-1] == "Net.body.1.linear"
    assert "is_bw=True" in out["parents when the output's gradient arrived"]
    assert out["is_bw during the forward pass"] is False
    assert all(v is True for k, v in topic.aliases().items() if " is " in k)
