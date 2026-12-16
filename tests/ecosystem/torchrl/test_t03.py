"""Check that torchrl/03 shows what its comments claim about modules and exploration."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torchrl")

from torch_tour.ecosystem.torchrl import t03_modules as topic


def test_network_shapes_and_lazy_layers():
    rows = {r["module"]: r for r in topic.networks(width=16, depth=2, image=32)}
    assert rows["MLP(in_features=4, out_features=2)"]["output"] == "(8, 2)"
    eager = rows["MLP(in_features=4, out_features=2)"]["parameters"]
    lazy = rows["MLP(out_features=2) (lazy)"]
    assert lazy["lazy until the first call"] is True and lazy["parameters"] == eager
    assert rows["DuelingCnnDQNet(out_features=4)"]["output"] == "(8, 4)"
    # 4 inputs x 2 outputs, mu and sigma for weights and biases.
    assert rows["NoisyLinear(4, 2)"]["parameters"] == 2 * (4 * 2 + 2)


def test_modules_write_the_default_keys():
    rows = {r["module"]: r for r in topic.actors_and_critics()}
    assert (
        rows["ProbabilisticActor + TanhNormal"]["writes"] == "action, action_log_prob, loc, scale"
    )
    assert rows["ValueOperator"]["writes"] == "state_value"
    assert rows["QValueActor"]["writes"] == "action, action_value, chosen_action_value"
    safe = rows["SafeModule (projects into spec)"]["action"]
    assert safe.abs().max() <= 1.0


def test_default_interaction_is_deterministic():
    out = topic.exploration_types()
    assert out["exploration_type() outside any context"] is None
    a, b = out["no context: two calls give"]
    assert torch.equal(a, b)
    assert torch.equal(a, out["DETERMINISTIC: two calls give"][0])
    r1, r2 = out["RANDOM: two calls give"]
    assert not torch.equal(r1, r2)
    assert out["MODE: two calls give"].startswith("RuntimeError")


def test_distribution_supports():
    out = topic.distributions(loc=2.0, scale=1.5, samples=2000)
    samples = out["samples"]
    for name in ("TanhNormal(low=-1, high=1)", "TruncatedNormal(low=-1, high=1)"):
        assert samples[name].abs().max() <= 1.0, name
    assert samples["Normal (torch)"].abs().max() > 1.0
    assert out["MaskedCategorical probs (action 1 masked)"][1] == 0
    assert out["MaskedCategorical sample counts"][1] == 0
    assert out["TanhDelta(2.0, low=-1, high=1).sample() = tanh(2)"] == pytest.approx(
        torch.tanh(torch.tensor(2.0)).item(), abs=1e-5
    )
    assert out["IndependentNormal log_prob sums over the action dim"] == ()


def test_exploration_schedules_anneal_linearly():
    out = topic.exploration_schedules(steps=120, annealing=100)
    eps = out["EGreedyModule eps"]
    assert eps[0] == 1.0 and eps[50] == pytest.approx(1.0 - 0.95 * 0.5, abs=1e-4)
    assert eps[-1] == pytest.approx(0.05, abs=1e-6)
    sigma = out["AdditiveGaussianModule sigma"]
    assert sigma[0] == 0.5 and sigma[-1] == pytest.approx(0.05, abs=1e-6)
    # At eps = 1 a uniform random action still matches the greedy one 1 time in 4.
    early = sum(out["share of non-greedy actions"][:10]) / 10
    assert 0.55 < early < 0.95


def test_shared_trunk_counts_parameters_once():
    out = topic.shared_trunk(hidden=16)
    joint, policy, value = out["parameters: joint / policy / value"]
    trunk = 4 * 16 + 16 + 16 * 16 + 16
    assert joint == policy + value - trunk
    assert out["policy shares the trunk tensors"] and out["value shares the trunk tensors"]


def test_recurrent_state_resets_and_modes_agree():
    out = topic.recurrent_policy(steps=12, max_steps=4)
    assert out["is_init"].nonzero().flatten().tolist() == [0, 4, 8]
    assert out["recurrent mode == step by step"] is True
    assert out["primer adds to the env"] == ["recurrent_state_h", "recurrent_state_c"]


def test_noisy_layer_noise_depends_on_exploration_type():
    out = topic.noisy_layers()
    assert out["RANDOM: same output until reset_noise"] is True
    assert out["RANDOM: output after reset_noise differs"] is True
    assert out["DETERMINISTIC uses weight_mu only"] is True
