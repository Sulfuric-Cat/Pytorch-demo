"""Check that core/08 shows what its comments claim about torch.distributions."""

from __future__ import annotations

import inspect
import math

import pytest
import torch
import torch.distributions as D
from torch.distributions.relaxed_bernoulli import LogitRelaxedBernoulli

from torch_tour.core import t08_distributions as topic
from torch_tour.training import history


def test_galleries_cover_every_distribution_class():
    shown = (
        set(topic.continuous_gallery(n=50))
        | set(topic.discrete_gallery(n=50))
        | set(topic.multivariate_gallery(n=50))
    )
    classes = {
        name
        for name in D.__all__
        if inspect.isclass(getattr(D, name)) and issubclass(getattr(D, name), D.Distribution)
    } - {"Distribution", "ExponentialFamily"}
    classes.add(LogitRelaxedBernoulli.__name__)  # documented, but not re-exported
    assert classes - shown == set()
    assert len(shown) == 42


def test_continuous_densities_agree_with_samples():
    for name, record in topic.continuous_gallery(n=20000, seed=1).items():
        x, density, samples = record["x"], record["density"], record["samples"]
        assert torch.isfinite(density).all(), name
        mass_on_grid = torch.trapezoid(density, x).item()
        inside = ((samples >= x[0]) & (samples <= x[-1])).float().mean().item()
        # The integral of exp(log_prob) over the plotted range must equal the
        # share of samples that fall inside it.
        assert mass_on_grid == pytest.approx(inside, abs=0.03), name
        assert mass_on_grid <= 1.01, name


def test_discrete_mass_agrees_with_frequencies():
    for name, record in topic.discrete_gallery(n=20000, seed=1).items():
        assert torch.allclose(record["mass"], record["frequency"], atol=0.02), name
    geometric = topic.discrete_gallery(n=2000)["Geometric"]
    assert geometric["samples"].min() == 0  # counts failures, so zero is possible


def test_multivariate_records():
    gallery = topic.multivariate_gallery(n=4000, seed=1)
    for name in ("Multinomial", "OneHotCategorical", "OneHotCategoricalStraightThrough"):
        assert torch.allclose(gallery[name]["observed"], gallery[name]["expected"], atol=0.15)
    simplex = gallery["Dirichlet"]["points"]
    assert (simplex.sum(dim=1) <= 1).all() and (simplex >= 0).all()
    assert gallery["LKJCholesky"]["points"].abs().max() <= 1
    assert gallery["Wishart"]["info"]["event_shape"] == (2, 2)
    assert gallery["Independent"]["info"]["event_shape"] == (2,)
    assert gallery["OneHotCategorical"]["info"]["has_rsample"] is False
    assert gallery["OneHotCategoricalStraightThrough"]["info"]["has_rsample"] is True


def test_distribution_methods():
    out = topic.distribution_methods("Normal", loc=1.0, scale=2.0)
    facts = out["facts"]
    assert facts["mean"] == 1.0 and facts["stddev"] == 2.0 and facts["variance"] == 4.0
    assert facts["cdf(icdf(q)) returns q"] is True
    assert facts["entropy() in nats"] == pytest.approx(
        0.5 * math.log(2 * math.pi * math.e * 4), abs=1e-3
    )
    assert facts["perplexity()"] == pytest.approx(math.exp(facts["entropy() in nats"]), rel=1e-3)
    assert (out["cdf(x)"].diff() >= 0).all()
    # Cauchy has no mean: the property reports NaN instead of raising.
    assert math.isnan(topic.distribution_methods("Cauchy")["facts"]["mean"])


def test_rsample_is_unbiased_and_less_noisy_than_the_score_function():
    facts = topic.sample_vs_rsample(mu=1.5, sigma=1.0, n=100, replicas=2000)["facts"]
    assert facts["rsample: mean of estimates"] == pytest.approx(3.0, abs=0.05)
    assert facts["score function: mean of estimates"] == pytest.approx(3.0, abs=0.1)
    assert facts["rsample: std of estimates"] < facts["score function: std of estimates"] / 2
    assert facts["rsample(...).requires_grad"] is True
    assert facts["sample(...).requires_grad"] is False
    assert facts["Bernoulli.has_rsample"] is False


def test_batch_and_event_shapes():
    rows = {row["distribution"]: row for row in topic.shapes(batch=4, event=3, draws=2)}
    plain = rows["Normal(zeros(b, e), ones(b, e))"]
    assert plain["batch_shape"] == (4, 3) and plain["event_shape"] == ()
    assert plain["log_prob(sample).shape"] == (2, 4, 3)
    one = rows["Independent(Normal(...), 1)"]
    assert one["batch_shape"] == (4,) and one["event_shape"] == (3,)
    assert one["log_prob(sample).shape"] == (2, 4)
    assert rows["Independent(Normal(...), 2)"]["log_prob(sample).shape"] == (2,)
    assert rows["Categorical(probs of shape (b, e))"]["sample((2,)).shape"] == (2, 4)
    assert rows["OneHotCategorical(probs of shape (b, e))"]["sample((2,)).shape"] == (2, 4, 3)
    # Every case except Categorical draws the same (draws, b, e) block of numbers.
    assert sum(row["sample((2,)).shape"] == (2, 4, 3) for row in rows.values()) == 7


def test_kl_matrix():
    out = topic.kl_matrix()
    names, matrix = out["names"], out["matrix"]
    cell = lambda p, q: matrix[names.index(p)][names.index(q)]  # noqa: E731
    assert all(matrix[i][i] == 0 for i in range(len(names)))
    assert cell("Normal(0, 1)", "Normal(1, 2)") == pytest.approx(math.log(2) + 2 / 8 - 0.5)
    assert cell("Normal(0, 1)", "Normal(1, 2)") != cell("Normal(1, 2)", "Normal(0, 1)")
    assert cell("Normal(0, 1)", "Uniform(-1, 1)") == math.inf
    assert math.isfinite(cell("Uniform(-1, 1)", "Normal(0, 1)"))
    assert cell("Normal(0, 1)", "Cauchy(0, 1)") is None
    facts = out["facts"]
    assert facts["the same by Monte Carlo"] == pytest.approx(
        facts["KL(Normal(0,1) || Normal(1,2)) closed form"], abs=0.02
    )


def test_registered_kl_matches_monte_carlo():
    out = topic.custom_kl(scale=1.5, rate=0.7, samples=200000)
    assert out["kl_divergence(HalfNormal, Exponential)"].startswith("NotImplementedError")
    assert out["kl_divergence(FoldedNormal, Exponential) after register_kl"] == pytest.approx(
        out["Monte Carlo estimate"], abs=0.01
    )
    # The registration is for the subclass only: the built-in pair stays unregistered.
    with pytest.raises(NotImplementedError):
        D.kl_divergence(D.HalfNormal(1.0), D.Exponential(1.0))


def test_scalar_transforms():
    rows = {row["transform"]: row for row in topic.scalar_transforms()["rows"]}
    for name, row in rows.items():
        if row["bijective"]:
            assert row["max |inv(y) - x|"] < 1e-2, name
    out = topic.scalar_transforms(shift=1.0, stretch=3.0)
    rows = {row["transform"]: row for row in out["rows"]}
    # tanh(1 + 3 * 3) is exactly 1.0 in float32, so its inverse is infinite.
    assert rows["ComposeTransform([Affine, Tanh])"]["max |inv(y) - x|"] == math.inf
    assert rows["AbsTransform()"]["bijective"] is False
    curves = out["curves"]
    # d/dx exp(x) = exp(x), so the log-Jacobian of ExpTransform is x itself.
    assert torch.allclose(curves["ExpTransform()"]["log|dy/dx|"], curves["ExpTransform()"]["x"])
    affine = curves["AffineTransform(1.0, 3.0)"]
    assert torch.allclose(affine["y"], 1.0 + 3.0 * affine["x"])
    assert torch.allclose(affine["log|dy/dx|"], torch.full_like(affine["x"], math.log(3.0)))
    assert curves["AbsTransform()"]["log|dy/dx|"].isnan().all()


def test_structured_transforms_reach_their_constraints():
    rows = {row["transform"]: row for row in topic.structured_transforms(seed=3)}
    assert all(row["check"] in (True, "-") for row in rows.values())
    assert rows["StickBreakingTransform()"]["output shape"] == (4,)
    assert rows["StickBreakingTransform()"]["bijective"] is True
    assert rows["SoftmaxTransform()"]["bijective"] is False
    assert rows["CorrCholeskyTransform()"]["output shape"] == (3, 3)
    assert rows["IndependentTransform(ExpTransform(), 1)"]["log|det J| shape"] == (3,)
    assert rows["StackTransform([Exp, Sigmoid, identity])"]["log|det J| shape"] == (3, 3)
    spd = rows["PositiveDefiniteTransform()"]["output"]
    assert torch.linalg.eigvalsh(spd).min() > 0


def test_transformed_normal_is_lognormal():
    facts = topic.transformed_distribution(loc=0.3, scale=0.7)["facts"]
    assert facts["max |log_prob difference| to LogNormal"] < 1e-5
    assert facts["log_prob(1.7)"] == pytest.approx(facts["base.log_prob(log 1.7) - log 1.7"])
    assert facts["has_rsample (inherited from the base)"] is True
    assert facts["logistic.icdf(0.5) == loc"] is True


def test_constraint_registry_lookups():
    out = topic.constraints_and_registry()
    rows = {row["constraint"]: row for row in out["rows"]}
    assert rows["simplex"]["transform_to"] == "SoftmaxTransform"
    assert rows["simplex"]["biject_to"] == "StickBreakingTransform"
    assert rows["positive"]["biject_to"] == "ExpTransform -> AffineTransform"
    assert rows["positive_definite"]["biject_to"] == "-"
    assert rows["positive_definite"]["transform_to"] == "PositiveDefiniteTransform"
    assert rows["boolean"]["transform_to"] == "-"
    assert rows["half_open_interval(0, 1)"]["accepts of [-1.5, 0, 0.5, 1, 3]"] == [0.0, 0.5]
    assert rows["unit_interval"]["accepts of [-1.5, 0, 0.5, 1, 3]"] == [0.0, 0.5, 1.0]
    facts = out["facts"]
    assert facts["simplex.check([0.2, 0.3, 0.5])"] and not facts["simplex.check([0.2, 0.3, 0.6])"]
    assert facts["is_dependent(Categorical.support)"] is True
    assert facts["is_dependent(Normal.support)"] is False
    # The private registry did not change the global one.
    assert type(D.transform_to(D.constraints.positive)).__name__ == "ComposeTransform"
    assert torch.allclose(
        facts["my registry: positive -> softplus"],
        torch.nn.functional.softplus(torch.tensor([-20.0, 0.0, 20.0])),
    )


def test_mixture_density():
    out = topic.mixture(weight=0.4, separation=4.0, n=20000)
    facts = out["facts"]
    assert facts["log_prob equals logsumexp over components"] is True
    assert facts["mean (weights @ component means)"] == pytest.approx(0.4 * -2 + 0.6 * 2)
    assert facts["2-D mixture: batch_shape, event_shape"] == ((), (2,))
    density = out["curves"]["mixture density"]
    parts = out["curves"]["0.40 x component 0"] + out["curves"]["0.60 x component 1"]
    assert torch.allclose(density, parts, atol=1e-5)
    assert out["samples"].mean().item() == pytest.approx(0.4, abs=0.06)


@pytest.mark.parametrize("start", [True, False])
def test_validate_args_catches_errors_and_default_is_restored(start):
    # Importing torchrl switches the default off, so the demo must work, and
    # restore the default, whichever way it finds it.
    previous = D.Distribution._validate_args
    D.Distribution.set_default_validate_args(start)
    try:
        out = topic.validate_args()
        assert out["validation on when the demo started"] is start
        assert out["Normal(0, -1)"].startswith("ValueError: Expected parameter scale")
        assert out["Beta(2, 2).log_prob(1.5)"].startswith("ValueError: Expected value argument")
        assert out["Normal(0, -1, validate_args=False).log_prob(0)"].isnan()
        assert out["Exponential(1, validate_args=False).log_prob(-2)"] == 2.0
        assert "Normal(loc" in out["after set_default_validate_args(False): Normal(0, -1)"]
        assert out["default restored"] is True
        assert D.Distribution._validate_args is start
    finally:
        D.Distribution.set_default_validate_args(previous)


def test_probs_and_logits():
    out = topic.probs_and_logits()
    assert torch.allclose(
        out["Categorical(logits=[1, 2, 3]).probs  (softmax)"],
        torch.softmax(torch.tensor([1.0, 2.0, 3.0]), dim=0),
    )
    assert torch.allclose(
        out["Categorical(probs=[1, 2, 3]).probs  (divided by the sum)"],
        torch.tensor([1.0, 2.0, 3.0]) / 6,
    )
    assert out["Bernoulli(logits=-200).log_prob(1)"] == -200.0
    assert out["broadcast_all(1.0, zeros(3), zeros(2, 1)) shapes"] == [(2, 3)] * 3
    assert out["tril_matrix_to_vec(that)"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    clamped = out["clamp_probs([0, 1])"]
    assert clamped[0] > 0 and clamped[1] < 1


def test_maximum_likelihood_recovers_the_parameters():
    steps = list(topic.fit_by_maximum_likelihood(steps=300, n=2000, seed=1))
    h = history(steps)
    assert len(steps) == 300 and h["loss"][-1] < h["loss"][0]
    assert h["concentration"][-1] == pytest.approx(3.0, rel=0.15)
    assert h["rate"][-1] == pytest.approx(2.0, rel=0.15)
    # At the optimum the gradient of the likelihood vanishes.
    assert steps[-1].grad_norm < 1e-2
