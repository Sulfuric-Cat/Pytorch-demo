"""Check that torchrl/01 shows what its comments claim about specs and environments."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torchrl")

from torch_tour.ecosystem.torchrl import t01_envs_specs as topic


def test_every_spec_samples_legal_values():
    rows = topic.spec_gallery(seed=3)
    assert {r["spec"] for r in rows} >= {
        "Bounded",
        "Unbounded",
        "Categorical",
        "OneHot",
        "Binary",
        "MultiCategorical",
        "MultiOneHot",
        "Composite",
        "NonTensor",
    }
    assert all(r["is_in(rand())"] for r in rows)
    classes = {r["spec"]: r["class"] for r in rows}
    assert classes["Bounded"] == "BoundedContinuous"
    assert classes["Bounded (int)"] == "BoundedDiscrete"
    assert classes["Unbounded"] == "UnboundedContinuous"


def test_projection_and_encodings():
    out = topic.spec_operations(value=3.5)
    assert out["is_in(raw)"] is False
    assert out["project(raw) (clamps into the box)"].tolist() == [2.0, -2.0, 0.5]
    assert out["MultiCategorical.project([5, -1, 2]) (clamps each category)"].tolist() == [1, 0, 2]
    assert out["OneHot.to_categorical(encode(2))"] == 2
    assert out["Categorical.to_one_hot(1)"].tolist() == [False, True, False, False]
    assert out["MultiCategorical.enumerate().shape"] == (24, 3)
    assert out["Composite.expand(8).rand().batch_size"] == (8,)
    assert out["Stacked spec class and shape"] == "Stacked (2, -1)"
    assert set(out["DEFAULT_DONE_KEYS"]) == {"done", "terminated", "truncated"}
    assert topic.spec_operations(value=1.0)["is_in(raw)"] is True


def test_grid_world_specs_and_dynamics():
    env = topic.make_grid_world(size=5)
    td = env.reset()
    assert td["position"].tolist() == [0, 0]
    # From the start cell only "right" and "down" lead somewhere.
    assert td["action_mask"].tolist() == [False, True, True, False]
    td["action"] = torch.tensor(0)  # up: blocked by the border
    nxt = env.step(td)["next"]
    assert nxt["position"].tolist() == [0, 0]
    assert nxt["reward"].item() == pytest.approx(-0.04)
    # Walk the shortest path around the wall: right 4 times, down 4 times.
    td = env.reset()
    for action in [1, 1, 1, 1, 2, 2, 2, 2]:
        td["action"] = torch.tensor(action)
        td = env.step(td)
        last = td["next"].clone()
        td = topic.rl_envs.step_mdp(td)
    assert last["position"].tolist() == [4, 4]
    assert last["terminated"].item() and last["done"].item() and not last["truncated"].item()
    assert last["reward"].item() == 1.0


def test_grid_world_truncates_at_max_steps():
    env = topic.make_grid_world(size=5, max_steps=3)
    td = env.reset()
    for _ in range(3):
        td["action"] = torch.tensor(0)
        td = env.step(td)
        flags = td["next"].clone()
        td = topic.rl_envs.step_mdp(td)
    assert flags["truncated"].item() and flags["done"].item() and not flags["terminated"].item()


def test_layout_puts_reward_under_next():
    out = topic.tensordict_layout()
    assert "action" in out["root keys after step()"]
    assert "reward" in out["keys under 'next' after step()"]
    assert out["'reward' only under next"] is True
    assert out["position: root then next"] == ([0, 0], [0, 1])
    assert out["fake_tensordict() keys == step keys"] is True


def test_rollout_shapes_and_auto_reset():
    out = topic.rollout_and_done(steps=100, batch=3)
    assert out["shape with break_when_any_done=True"] == (3, 40)
    assert out["shape with break_when_any_done=False"] == (3, 100)
    # 40-step episodes: two complete ones fit in 100 steps.
    assert out["episodes finished per env"] == [2, 2, 2]
    assert out["set_truncated=True: last step truncated"] == [True, True, True]


def test_builtin_envs_run_without_a_simulator():
    out = topic.builtin_envs(steps=30)
    assert len(out["pendulum"]["theta"]) == 30
    boards = out["tictactoe"]["boards"]
    # Each move adds exactly one mark.
    assert [(b > 0).sum().item() for b in boards] == list(range(1, len(boards) + 1))
    assert out["tictactoe"]["legal moves at start (mask)"] == 9
    assert out["get_available_libraries()"]["gym"] in (True, False)


def test_creators_and_implement_for():
    out = topic.creators_and_utils()
    assert out["implement_for picked"] == "the implementation for torch >= 2.0"
    assert out["implement_for with a missing package"].startswith("ModuleNotFoundError")
    assert out["meta_data observation keys"] == [
        "action_mask",
        "observation",
        "position",
        "step_count",
    ]
    if not torch.cuda.is_available():
        assert set(out["cuda_memory_stats()"].values()) == {0.0}


def test_seeding_does_not_touch_global_rng():
    state = torch.get_rng_state()
    topic.make_point_mass(seed=5).reset()
    topic.spec_gallery(seed=1)
    assert torch.equal(state, torch.get_rng_state())
