"""Check that torchrl/08 shows what its comments claim about DQN and SAC."""

from __future__ import annotations

import math

import pytest
import torch

pytest.importorskip("torchrl")

from torch_tour.ecosystem.torchrl import t08_dqn_sac as topic


def test_dqn_finds_the_shortest_path_on_a_small_grid():
    threads = torch.get_num_threads()
    records = list(topic.train_dqn(size=4, total_frames=4000, init_random_frames=600, eval_every=5))
    assert torch.get_num_threads() == threads
    # Epsilon stays at 1 during the random warm-up, then decays to eps_end.
    assert records[0].exploration == 1.0
    assert records[-1].exploration == pytest.approx(0.05)
    last = records[-1]
    # 4 x 4 grid: 6 moves, so 5 steps cost 0.04 and the goal pays 1.
    assert last.eval_return == pytest.approx(1 - 0.04 * 5, abs=1e-5)
    assert last.q_map.shape == (4, 4) and last.greedy.shape == (4, 4)


def test_sac_learns_the_point_mass():
    records = list(topic.train_sac(total_frames=4000, init_random_frames=500, eval_every=10))
    first = next(r.episode_return for r in records if not math.isnan(r.episode_return))
    assert records[-1].episode_return > first
    # The learned temperature shrinks from its initial value.
    assert records[-1].exploration < 0.2
    assert records[-1].eval_path.shape == (50, 2)
    assert all(math.isnan(r.loss) for r in records[:4])  # warm-up: no updates yet
