"""Check that torchrl/05 shows what its comments claim about replay buffers."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torchrl")

from torch_tour.ecosystem.torchrl import t05_replay_buffers as topic


def test_storages_wrap_around_like_a_ring():
    out = topic.storages(capacity=8, items=11)
    expected = [8, 9, 10, 3, 4, 5, 6, 7]
    assert out["ListStorage contents"] == expected
    assert out["LazyTensorStorage contents"].tolist() == expected
    assert out["LazyMemmapStorage contents"].tolist() == expected
    assert "obs.memmap" in out["files LazyMemmapStorage wrote"]
    assert out["len(buffer)"] == 8


def test_sampling_without_replacement_covers_everything_once_per_pass():
    out = topic.samplers(size=12, batch_size=4, batches=6)
    assert out["SamplerWithoutReplacement"]["times each index was drawn"].tolist() == [2] * 12
    random_counts = out["RandomSampler"]["times each index was drawn"]
    assert random_counts.sum() == 24 and random_counts.max() > 2


def test_slices_stay_inside_one_episode():
    out = topic.slice_sampling(slice_len=4, num_slices=3)
    episodes = out["flat sample: episode"].view(3, 4)
    steps = out["flat sample: step in episode"].view(3, 4)
    assert (episodes == episodes[:, :1]).all()
    assert (steps.diff(dim=1) == 1).all()
    assert out["batch_time sample shape"] == (3, 8)


def test_short_episodes_are_skipped_with_strict_lengths():
    for _ in range(5):
        out = topic.slice_sampling(slice_len=5, num_slices=4, seed=_)
        # Episode 2 has only 4 steps.
        assert 2 not in out["flat sample: episode"].tolist()


def test_priorities_shape_the_sampling_distribution():
    out = topic.prioritized(alpha=0.7, beta=0.5, size=16, samples=4000)
    counts, expected = out["times sampled"], out["expected"]
    assert counts.sum() == expected.sum().round()
    # The largest priority is drawn several times more often than the smallest.
    assert counts[-1] > 4 * counts[0]
    corr = torch.corrcoef(torch.stack([counts, expected]))[0, 1]
    assert corr > 0.9
    weights = out["importance weight per index"]
    assert weights.max() == pytest.approx(1.0) and weights[0] == weights.max()


def test_alpha_zero_is_uniform_and_beta_zero_gives_unit_weights():
    out = topic.prioritized(alpha=0.0, beta=0.0, size=8, samples=800)
    assert torch.allclose(out["expected"], out["expected"][0].expand(8))
    sampled = out["importance weight per index"][out["times sampled"] > 0]
    assert torch.allclose(sampled, torch.ones_like(sampled))


def test_writers_transforms_and_ensemble():
    out = topic.writers_and_transforms()
    assert out["RoundRobinWriter keeps the newest"] == [3.0, 7.0, 9.0]
    assert out["TensorDictMaxValueWriter keeps the best"] == [5.0, 7.0, 9.0]
    assert "obs_x2" in out["transform adds on sample"]
    torch.testing.assert_close(
        out["reward to go (gamma 0.5, rewards all 1)"],
        torch.tensor([1.875, 1.75, 1.5, 1.0, 1.75, 1.5, 1.0]),
    )
    assert out["ensemble sample (one row per buffer)"].tolist() == [[0.0] * 3, [1.0] * 3]


def test_checkpoint_restores_data_priorities_and_cursor():
    out = topic.checkpointing(items=10)
    assert out["restored length"] == 10
    assert out["same data"] and out["same priorities (p_i^alpha from the sum tree)"]
    assert out["write cursor carried over"]
    assert "sampler/sumtree.memmap" in out["files in the checkpoint"]
