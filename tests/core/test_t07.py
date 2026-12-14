"""Check that core/07 shows what its comments claim about random streams."""

from __future__ import annotations

import pytest
import torch

from torch_tour.core import t07_random as topic


def test_generator_snapshot_replays_and_clone_matches():
    out = topic.generator_basics(seed=7)
    assert out["replay equals second draw"] is True
    assert out["clone_state() twin draws the same"] is True
    assert out["g.initial_seed()"] == 7
    assert out["fresh.initial_seed() == that seed"] is True
    assert not torch.equal(out["first draw"], out["second draw"])


def test_global_rng_demo_restores_the_global_stream():
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    out = topic.global_rng(seed=5)
    assert torch.equal(torch.rand(3), expected), "the demo must not move the global stream"
    assert out["same seed, same numbers"] and out["set_rng_state replays"]
    assert out["extra call shifted the stream"] is True
    # One extra scalar draw shifts the stream by exactly one number.
    assert torch.equal(out["after one extra rand(1)"][:2], out["rand after manual_seed(seed)"][1:])


def test_fork_rng_isolates():
    out = topic.fork_rng_isolation()
    assert out["stream untouched by the block"] is True
    assert out["stream changed without it"] is True


@pytest.mark.parametrize(
    ("name", "mean", "std"),
    [
        ("rand(n)  uniform on [0, 1)", 0.5, 12**-0.5),
        ("randn_like(x)", 0.0, 1.0),
        ("randint(0, 10, (n,))", 4.5, (99 / 12) ** 0.5),
        ("normal(2.0, 0.5, (n,))", 2.0, 0.5),
        ("bernoulli(p=0.3)", 0.3, (0.3 * 0.7) ** 0.5),
        ("multinomial(weights 1:3:6)", 1.5, 0.45**0.5),
        ("poisson(rate=4)", 4.0, 2.0),
        ("binomial(count=10, prob=0.3)", 3.0, 2.1**0.5),
    ],
)
def test_sampler_moments(name, mean, std):
    samples = topic.sampler_gallery(n=20000, seed=1)[name]
    assert samples.mean().item() == pytest.approx(mean, abs=0.06)
    assert samples.std().item() == pytest.approx(std, abs=0.06)


def test_randperm_is_a_permutation():
    perm = topic.sampler_gallery(n=500)["randperm(n)"]
    assert torch.equal(perm.sort().values, torch.arange(500.0))


def test_inplace_sampler_supports():
    out = topic.inplace_sampler_gallery(n=20000, seed=2)
    assert out["exponential_(lambd=1.5)"].mean().item() == pytest.approx(1 / 1.5, abs=0.03)
    assert out["exponential_(lambd=1.5)"].min() >= 0
    geometric = out["geometric_(p=0.3)"]
    assert geometric.min() == 1 and geometric.mean().item() == pytest.approx(1 / 0.3, abs=0.1)
    uniform = out["uniform_(-1, 1)"]
    assert uniform.min() >= -1 and uniform.max() < 1
    integers = out["random_(0, 10)"]
    assert integers.min() == 0 and integers.max() == 9
    assert out["cauchy_(median=0, sigma=1)"].median().abs() < 0.1
    assert out["log_normal_(mean=0, std=0.5)"].log().std().item() == pytest.approx(0.5, abs=0.02)
    assert out["bernoulli_(p=0.7)"].mean().item() == pytest.approx(0.7, abs=0.02)


def test_multinomial_with_and_without_replacement():
    without = topic.index_sampling(num_samples=4, replacement=False)
    assert without["has duplicates"] is False
    assert without["index 4 (probability 0) ever drawn"] is False
    assert torch.allclose(
        without["frequency of each index as first pick"], without["probs"], atol=0.04
    )
    # All four possible categories are drawn in every trial.
    assert torch.allclose(without["frequency over all picks"][:4], torch.full((4,), 0.25))
    # The unchecked case the demo documents: the impossible index comes last.
    too_many = without["5 draws without replacement from 4 possible"]
    assert too_many[-1] == 4 and sorted(too_many.tolist()) == [0, 1, 2, 3, 4]

    with_replacement = topic.index_sampling(num_samples=4, replacement=True)
    assert torch.allclose(
        with_replacement["frequency over all picks"], with_replacement["probs"], atol=0.03
    )


def test_sobol_is_more_even_than_uniform():
    for scramble in (False, True):
        out = topic.sobol_vs_uniform(n=256, scramble=scramble, seed=3)
        discrepancy = out["L2-star discrepancy (lower = more even)"]
        assert discrepancy["sobol"] < discrepancy["uniform"] / 3
        assert out["empty cells of an 8x8 grid"]["sobol"] == 0
        assert out["first 16 points: points per cell of a 4x4 grid"] == [1] * 16
        assert out["fast_forward(n - 2) then draw(2) equals the last two points"] is True
    # The unscrambled sequence starts at the origin; scrambling removes that point.
    assert torch.equal(topic.sobol_vs_uniform(n=16, scramble=False)["sobol"][0], torch.zeros(2))


def test_sobol_integration_beats_monte_carlo():
    out = topic.sobol_integration(max_power=10, repeats=10)
    errors = out["rms error"]
    assert out["n"] == [16, 32, 64, 128, 256, 512, 1024]
    assert errors["scrambled Sobol"][-1] < errors["uniform (torch.rand)"][-1] / 5


def test_reproducibility_claims():
    out = topic.reproducibility(seed=4)
    assert out["splitting one rand call keeps the values"] is True
    assert out["randn(15) and randn(16) start the same"] is False
    assert out["same values when the draw order is swapped"] is False
    assert out["the first draw got the same values either way"] is True
    assert (
        out["DataLoader order, generator seed 4"] == out["DataLoader order, generator seed 4 again"]
    )
    assert sorted(out["DataLoader order, generator seed 4"]) == list(range(8))
    assert out["DataLoader order, generator seed 4"] != out["DataLoader order, generator seed 5"]


def test_dataloader_workers_get_consecutive_seeds():
    out = topic.dataloader_worker_seeds(num_workers=2, seed=0)
    assert out["second run with the same loader seed is identical"] is True
    assert out["another loader seed gives other numbers"] is True
    assert out["worker seeds are consecutive (base + worker id)"] is True
    assert {row["worker"] for row in out["items"]} == {0, 1}
    assert out["torch.random.thread_safe_generator() in the main process"] == "None"


def test_deterministic_mode_raises_warns_and_is_restored():
    out = topic.deterministic_algorithms()
    assert out["enabled by default"] is False
    assert out["put_ with accumulate=False"].startswith("RuntimeError: put_ does not have a determ")
    assert out["warn_only: put_ gave"] == "UserWarning and ran"
    modes = out["set_deterministic_debug_mode"]
    assert [m["get_deterministic_debug_mode()"] for m in modes.values()] == [0, 1, 2]
    assert modes["warn"] == {
        "get_deterministic_debug_mode()": 1,
        "enabled": True,
        "warn only": True,
    }
    assert modes["error"]["warn only"] is False
    assert torch.are_deterministic_algorithms_enabled() is False
    assert torch.get_deterministic_debug_mode() == 0


def test_uninitialized_memory_is_filled_in_deterministic_mode():
    out = topic.uninitialized_memory()
    assert out["deterministic: torch.empty(3)"].isnan().all()
    assert out["deterministic: torch.empty(0).resize_(3)"].isnan().all()
    assert (out["deterministic: torch.empty(3, dtype=int32)"] == torch.iinfo(torch.int32).max).all()
    assert torch.utils.deterministic.fill_uninitialized_memory is True
    assert torch.are_deterministic_algorithms_enabled() is False
