"""Check that torchrl/10 shows what its comments claim about multi-agent and planning tools."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torchrl")

from torch_tour.ecosystem.torchrl import t10_multiagent_planning as topic


def test_group_maps_and_layout():
    out = topic.marl_layout(n_agents=3)
    maps = out["group maps"]
    assert maps["ALL_IN_ONE_GROUP"] == {"agents": ["agent_0", "agent_1", "agent_2"]}
    assert maps["ONE_GROUP_PER_AGENT"] == {f"agent_{i}": [f"agent_{i}"] for i in range(3)}
    assert out["grouping that forgets agents"].startswith("ValueError")
    shapes = out["rollout entry shapes (time first)"]
    assert shapes["agents.observation"] == (4, 3, 4)
    assert shapes["next.agents.reward"] == (4, 3, 1)
    assert shapes["next.done"] == (4, 1)


def test_centralized_and_shared_parameters():
    rows = [
        r
        for r in topic.multiagent_networks(n_agents=3, hidden=16)
        if r["network"] == "MultiAgentMLP"
    ]
    by = {(r["centralized"], r["share_params"]): r for r in rows}
    assert by[(False, True)]["agents whose output changed when agent 0's input changed"] == [0]
    assert by[(True, True)]["agents whose output changed when agent 0's input changed"] == [0, 1, 2]
    assert by[(False, False)]["parameters"] == 3 * by[(False, True)]["parameters"]


def test_mappo_improves_the_team_reward():
    records = list(topic.train_marl_ppo(algorithm="MAPPO", iterations=12))
    first = sum(r["team reward per step"] for r in records[:3]) / 3
    last = sum(r["team reward per step"] for r in records[-3:]) / 3
    assert last > first


def test_vdn_sums_and_qmix_mixes():
    out = topic.value_mixers()
    vdn, qmix = out["VDNMixer"], out["QMixer"]
    assert vdn["team Q (first step)"] == pytest.approx(vdn["sum of agent Qs"], abs=1e-5)
    assert vdn["mixer parameters"] == 0 and qmix["mixer parameters"] > 0


def test_planners_beat_the_baselines():
    for planner in ("CEM", "MPPI"):
        results = topic.planners(planner=planner, steps=20)["results"]
        assert results[planner]["return"] > results["zero force"]["return"]
        assert results[planner]["return"] > results["random"]["return"]


def test_mcts_scores_follow_torchrl_formulas():
    out = topic.mcts_scores(c=1.4)
    visits = torch.tensor([5.0, 10.0, 1.0, 2.0])
    mean = torch.tensor([3.0, 5.0, 0.0, 1.0]) / visits
    expected = mean + 1.4 * torch.tensor(18.0).sqrt() / (1 + visits)
    torch.testing.assert_close(out["UCBScore"], expected)
    assert topic.mcts_scores(c=0.0)["UCB picks child"] == 0


def test_dreamer_shapes():
    out = topic.dreamer_modules(batch=2)
    assert out["ObsDecoder reconstruction"] == (2, 3, 64, 64)
    assert out["RSSMPrior -> state, belief"] == ((2, 8), (2, 32))
    assert out["scales are positive"] is True


def test_decision_transformer_needs_transformers():
    from torch_tour.env import Unavailable, missing

    if missing("lib:transformers") is None:
        assert topic.decision_transformer()["hidden states"][-1] == 32
    else:
        with pytest.raises(Unavailable, match="transformers"):
            topic.decision_transformer()
