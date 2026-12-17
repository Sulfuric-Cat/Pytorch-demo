"""core/08 · Probability distributions.

`torch.distributions` turns parameters into objects that can sample, score
(`log_prob`) and differentiate through sampling (`rsample`). They are the
building blocks of variational autoencoders, policy gradients, Bayesian layers
and every loss that is a negative log-likelihood, so this topic builds each
class once and then takes the shared machinery apart.

Docs: https://docs.pytorch.org/docs/2.15/distributions.html
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator
from typing import Any

import torch
import torch.distributions as D
from torch import nn
from torch.distributions import constraints, transforms
from torch.distributions.constraint_registry import ConstraintRegistry, biject_to, transform_to
from torch.distributions.kl import kl_divergence, register_kl
from torch.distributions.relaxed_bernoulli import LogitRelaxedBernoulli
from torch.distributions.utils import (
    broadcast_all,
    clamp_probs,
    logits_to_probs,
    probs_to_logits,
    tril_matrix_to_vec,
    vec_to_tril_matrix,
)

from torch_tour.registry import Api, Topic, demo
from torch_tour.training import Step, fit, full_batch

_D = "torch.distributions."

TOPIC = Topic(
    id="core/08",
    title="Probability distributions",
    summary=(
        "Every distribution class drawn as density and samples, then the shared API: "
        "log_prob, rsample, shapes, KL divergence, transforms, constraints, mixtures "
        "and fitting parameters by maximum likelihood."
    ),
    apis=(
        # --- base classes and shared methods ---
        Api(_D + "distribution.Distribution"),
        Api(_D + "distribution.Distribution.sample"),
        Api(_D + "distribution.Distribution.rsample"),
        Api(_D + "distribution.Distribution.log_prob"),
        Api(_D + "distribution.Distribution.cdf"),
        Api(_D + "distribution.Distribution.icdf"),
        Api(_D + "distribution.Distribution.entropy"),
        Api(_D + "distribution.Distribution.perplexity"),
        Api(_D + "distribution.Distribution.mean"),
        Api(_D + "distribution.Distribution.mode"),
        Api(_D + "distribution.Distribution.variance"),
        Api(_D + "distribution.Distribution.stddev"),
        Api(_D + "distribution.Distribution.batch_shape"),
        Api(_D + "distribution.Distribution.event_shape"),
        Api(_D + "distribution.Distribution.expand"),
        Api(_D + "distribution.Distribution.support"),
        Api(_D + "distribution.Distribution.arg_constraints"),
        Api(_D + "distribution.Distribution.enumerate_support"),
        Api(_D + "distribution.Distribution.set_default_validate_args"),
        Api(_D + "exp_family.ExponentialFamily"),
        # --- continuous, one dimension ---
        Api(_D + "normal.Normal"),
        Api(_D + "laplace.Laplace"),
        Api(_D + "cauchy.Cauchy"),
        Api(_D + "studentT.StudentT"),
        Api(_D + "gumbel.Gumbel"),
        Api(_D + "uniform.Uniform"),
        Api(_D + "beta.Beta"),
        Api(_D + "kumaraswamy.Kumaraswamy"),
        Api(_D + "continuous_bernoulli.ContinuousBernoulli"),
        Api(_D + "exponential.Exponential"),
        Api(_D + "gamma.Gamma"),
        Api(_D + "chi2.Chi2"),
        Api(_D + "inverse_gamma.InverseGamma"),
        Api(_D + "fishersnedecor.FisherSnedecor"),
        Api(_D + "log_normal.LogNormal"),
        Api(_D + "weibull.Weibull"),
        Api(_D + "pareto.Pareto"),
        Api(_D + "generalized_pareto.GeneralizedPareto"),
        Api(_D + "half_normal.HalfNormal"),
        Api(_D + "half_cauchy.HalfCauchy"),
        Api(_D + "von_mises.VonMises"),
        Api(_D + "relaxed_bernoulli.RelaxedBernoulli"),
        Api(_D + "relaxed_bernoulli.LogitRelaxedBernoulli"),
        # --- discrete ---
        Api(_D + "bernoulli.Bernoulli"),
        Api(_D + "binomial.Binomial"),
        Api(_D + "geometric.Geometric"),
        Api(_D + "negative_binomial.NegativeBinomial"),
        Api(_D + "poisson.Poisson"),
        Api(_D + "categorical.Categorical"),
        # --- multivariate and wrappers ---
        Api(_D + "multivariate_normal.MultivariateNormal"),
        Api(_D + "lowrank_multivariate_normal.LowRankMultivariateNormal"),
        Api(_D + "dirichlet.Dirichlet"),
        Api(_D + "logistic_normal.LogisticNormal"),
        Api(_D + "multinomial.Multinomial"),
        Api(_D + "one_hot_categorical.OneHotCategorical"),
        Api(_D + "one_hot_categorical.OneHotCategoricalStraightThrough"),
        Api(_D + "relaxed_categorical.RelaxedOneHotCategorical"),
        Api(_D + "wishart.Wishart"),
        Api(_D + "lkj_cholesky.LKJCholesky"),
        Api(_D + "independent.Independent"),
        Api(_D + "mixture_same_family.MixtureSameFamily"),
        Api(_D + "transformed_distribution.TransformedDistribution"),
        # --- KL divergence ---
        Api(_D + "kl.kl_divergence"),
        Api(_D + "kl.register_kl"),
        # --- transforms ---
        Api(_D + "transforms.Transform"),
        Api(_D + "transforms.identity_transform"),
        Api(_D + "transforms.AbsTransform"),
        Api(_D + "transforms.AffineTransform"),
        Api(_D + "transforms.ExpTransform"),
        Api(_D + "transforms.PowerTransform"),
        Api(_D + "transforms.SigmoidTransform"),
        Api(_D + "transforms.SoftplusTransform"),
        Api(_D + "transforms.TanhTransform"),
        Api(_D + "transforms.CumulativeDistributionTransform"),
        Api(_D + "transforms.ComposeTransform"),
        Api(_D + "transforms.SoftmaxTransform"),
        Api(_D + "transforms.StickBreakingTransform"),
        Api(_D + "transforms.LowerCholeskyTransform"),
        Api(_D + "transforms.PositiveDefiniteTransform"),
        Api(_D + "transforms.CorrCholeskyTransform"),
        Api(_D + "transforms.ReshapeTransform"),
        Api(_D + "transforms.CatTransform"),
        Api(_D + "transforms.StackTransform"),
        Api(_D + "transforms.IndependentTransform"),
        # --- constraints ---
        Api(_D + "constraints.Constraint"),
        Api(_D + "constraints.Constraint.check"),
        Api(_D + "constraints.MixtureSameFamilyConstraint"),
        Api(_D + "constraints.dependent"),
        Api(_D + "constraints.is_dependent"),
        Api(_D + "constraints.interval"),
        Api(_D + "constraints.half_open_interval"),
        Api(_D + "constraints.greater_than"),
        Api(_D + "constraints.greater_than_eq"),
        Api(_D + "constraints.less_than"),
        Api(_D + "constraints.integer_interval"),
        Api(_D + "constraints.independent"),
        Api(_D + "constraints.multinomial"),
        Api(_D + "constraints.cat"),
        Api(_D + "constraints.stack"),
        Api(_D + "constraint_registry.ConstraintRegistry"),
        Api(_D + "constraint_registry.ConstraintRegistry.register"),
        Api(_D + "constraint_registry.biject_to"),
        Api(_D + "constraint_registry.transform_to"),
        # --- helpers ---
        Api(_D + "utils.probs_to_logits"),
        Api(_D + "utils.logits_to_probs"),
        Api(_D + "utils.clamp_probs"),
        Api(_D + "utils.broadcast_all"),
        Api(_D + "utils.tril_matrix_to_vec"),
        Api(_D + "utils.vec_to_tril_matrix"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/distributions.html",
        "https://docs.pytorch.org/docs/2.15/distributions.html#module-torch.distributions.kl",
        "https://docs.pytorch.org/docs/2.15/distributions.html#module-torch.distributions.transforms",
        "https://docs.pytorch.org/docs/2.15/distributions.html#module-torch.distributions.constraints",
    ),
)


def _try(compute) -> Any:
    """Value of a distribution property, or "n/a" where the class does not define it."""
    try:
        value = compute()
    except NotImplementedError:
        return "n/a"
    if isinstance(value, torch.Tensor):
        value = value.detach()
        return round(value.item(), 4) if value.numel() == 1 else value
    return value


def _describe(dist: D.Distribution) -> dict[str, Any]:
    """The facts worth knowing about any distribution object, as one table row."""
    return {
        "built as": repr(dist),
        "support": repr(dist.support),
        "batch_shape": tuple(dist.batch_shape),
        "event_shape": tuple(dist.event_shape),
        "has_rsample": dist.has_rsample,
        "exponential family": isinstance(dist, D.ExponentialFamily),
        "mean": _try(lambda: dist.mean),
        "variance": _try(lambda: dist.variance),
        "mode": _try(lambda: dist.mode),
        "entropy": _try(dist.entropy),
    }


@demo("Gallery: continuous distributions on the real line")
def continuous_gallery(n: int = 2000, seed: int = 0) -> dict[str, dict[str, Any]]:
    """Build every univariate continuous distribution; return its density and `n` samples.

    The density comes from `log_prob` on a grid, the histogram from `sample`,
    so a panel where the two disagree would reveal a wrong parameterization.
    """
    # Distribution.sample takes no generator, so the global stream is seeded.
    torch.manual_seed(seed)
    t = torch.tensor
    pi = math.pi
    # (distribution, grid start, grid end): the grid stays strictly inside the
    # support because log_prob validates its argument and raises outside it.
    specs: list[tuple[D.Distribution, float, float]] = [
        # --- support: all real numbers ---
        (D.Normal(loc=0.0, scale=1.0), -4, 4),
        (D.Laplace(loc=0.0, scale=1.0), -6, 6),
        (D.Cauchy(loc=0.0, scale=1.0), -8, 8),
        (D.StudentT(df=3.0), -6, 6),
        (D.Gumbel(loc=0.0, scale=1.0), -3, 7),
        (LogitRelaxedBernoulli(temperature=t(0.5), probs=t(0.3)), -8, 8),
        # VonMises lives on the circle: angles in [-pi, pi).
        (D.VonMises(loc=0.5, concentration=2.0), -pi, pi - 1e-3),
        # --- support: an interval ---
        (D.Uniform(low=-1.0, high=2.0), -1, 2 - 1e-3),
        (D.Beta(concentration1=2.0, concentration0=5.0), 0.005, 0.995),
        (D.Kumaraswamy(concentration1=2.0, concentration0=5.0), 0.005, 0.995),
        (D.ContinuousBernoulli(probs=0.8), 0.005, 0.995),
        # A Bernoulli made continuous (Gumbel-softmax with two classes); low
        # temperature pushes mass to 0 and 1, so the ends are cut off.
        (D.RelaxedBernoulli(temperature=t(0.5), probs=t(0.3)), 0.03, 0.97),
        # --- support: positive numbers ---
        (D.Exponential(rate=1.5), 0.01, 4),
        (D.Gamma(concentration=3.0, rate=2.0), 0.01, 5),
        (D.Chi2(df=4.0), 0.01, 14),
        (D.InverseGamma(concentration=3.0, rate=2.0), 0.01, 4),
        (D.FisherSnedecor(df1=5.0, df2=10.0), 0.01, 5),
        (D.LogNormal(loc=0.0, scale=0.5), 0.01, 4),
        (D.Weibull(scale=1.0, concentration=1.5), 0.01, 3),
        (D.HalfNormal(scale=1.0), 0.0, 3.5),
        (D.HalfCauchy(scale=1.0), 0.0, 8),
        (D.Pareto(scale=1.0, alpha=3.0), 1.0, 4),
        (D.GeneralizedPareto(loc=0.0, scale=1.0, concentration=0.2), 0.0, 6),
        # --- built from other distributions (each has its own demo below) ---
        (
            D.MixtureSameFamily(
                D.Categorical(probs=t([0.3, 0.7])),
                D.Normal(loc=t([-2.0, 1.0]), scale=t([0.5, 1.0])),
            ),
            -4,
            4,
        ),
        (D.TransformedDistribution(D.Normal(0.0, 1.0), [transforms.TanhTransform()]), -0.99, 0.99),
    ]
    gallery = {}
    for dist, low, high in specs:
        x = torch.linspace(low, high, 200)
        gallery[type(dist).__name__] = {
            "kind": "density",
            "x": x,
            "density": dist.log_prob(x).exp(),
            "samples": dist.sample((n,)),
            "info": _describe(dist),
        }
    return gallery


@demo("Gallery: discrete distributions")
def discrete_gallery(n: int = 2000, seed: int = 0) -> dict[str, dict[str, Any]]:
    """Probability mass from `log_prob` next to the frequencies of `n` samples."""
    torch.manual_seed(seed)
    probs = torch.tensor([0.1, 0.2, 0.3, 0.4])
    # (distribution, largest value shown). Geometric, NegativeBinomial and
    # Poisson have no upper bound, so their tail is cut for the plot.
    specs: list[tuple[D.Distribution, int]] = [
        (D.Bernoulli(probs=0.3), 1),
        (D.Binomial(total_count=10, probs=0.3), 10),
        # Number of failures before the first success: starts at 0, unlike
        # Tensor.geometric_ (core/07), which counts trials and starts at 1.
        (D.Geometric(probs=0.3), 14),
        (D.NegativeBinomial(total_count=5, probs=0.4), 14),
        (D.Poisson(rate=4.0), 12),
        (D.Categorical(probs=probs), 3),
    ]
    gallery = {}
    for dist, top in specs:
        k = torch.arange(top + 1.0)
        samples = dist.sample((n,)).float()
        gallery[type(dist).__name__] = {
            "kind": "mass",
            "x": k,
            "mass": dist.log_prob(k).exp(),
            "frequency": torch.bincount(samples.long(), minlength=top + 1)[: top + 1] / n,
            "samples": samples,
            "info": _describe(dist),
        }
    return gallery


@demo("Gallery: multivariate distributions")
def multivariate_gallery(n: int = 1000, seed: int = 0) -> dict[str, dict[str, Any]]:
    """Samples of every distribution whose events are vectors or matrices.

    Vector events are shown through two of their coordinates, count vectors
    through their average, matrix events through two of their entries.
    """
    torch.manual_seed(seed)
    t = torch.tensor
    probs = t([0.2, 0.3, 0.5])
    gallery: dict[str, dict[str, Any]] = {}

    def scatter(dist: D.Distribution, pick, labels: tuple[str, str]) -> None:
        gallery[type(dist).__name__] = {
            "kind": "scatter",
            "points": pick(dist.sample((n,))),
            "labels": labels,
            "info": _describe(dist),
        }

    def bars(dist: D.Distribution) -> None:
        gallery[type(dist).__name__] = {
            "kind": "bars",
            "expected": dist.mean,
            "observed": dist.sample((n,)).float().mean(dim=0),
            "info": _describe(dist),
        }

    first_two = lambda s: s[:, :2]  # noqa: E731
    cov = t([[1.0, 0.8], [0.8, 1.0]])
    scatter(D.MultivariateNormal(torch.zeros(2), covariance_matrix=cov), first_two, ("x0", "x1"))
    # Covariance = cov_factor @ cov_factor.T + diag(cov_diag): cheap in high
    # dimensions because only the low-rank factor is stored and inverted.
    scatter(
        D.LowRankMultivariateNormal(
            torch.zeros(2), cov_factor=t([[1.0], [-1.0]]), cov_diag=t([0.05, 0.05])
        ),
        first_two,
        ("x0", "x1"),
    )
    # Independent turns batch dimensions into event dimensions: two
    # independent normals become one 2-D event with a single log_prob.
    scatter(D.Independent(D.Normal(t([0.0, 0.0]), t([1.0, 0.3])), 1), first_two, ("x0", "x1"))
    # Points on the probability simplex: p0 + p1 + p2 = 1, so two coordinates show all.
    scatter(D.Dirichlet(concentration=t([2.0, 3.0, 5.0])), first_two, ("p0", "p1"))
    scatter(D.LogisticNormal(loc=torch.zeros(2), scale=torch.ones(2)), first_two, ("p0", "p1"))
    # Gumbel-softmax: a differentiable stand-in for one-hot samples.
    scatter(D.RelaxedOneHotCategorical(temperature=t(0.5), probs=probs), first_two, ("p0", "p1"))
    # Random positive-definite 2x2 matrices. In torch 2.15 Wishart.rsample warns
    # "Singular sample detected." on every call (its first singularity check
    # is inverted) and redraws; the samples are valid, so the warning is muted.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scatter(
            D.Wishart(df=5.0, covariance_matrix=torch.eye(2)),
            lambda s: torch.stack([s[:, 0, 0], s[:, 0, 1]], dim=1),
            ("S[0,0]", "S[0,1]"),
        )

    # LKJCholesky samples the Cholesky factor L of a random correlation matrix.
    def correlations(factors: torch.Tensor) -> torch.Tensor:
        corr = factors @ factors.mT
        return torch.stack([corr[:, 0, 1], corr[:, 0, 2]], dim=1)

    scatter(D.LKJCholesky(dim=3, concentration=2.0), correlations, ("corr[0,1]", "corr[0,2]"))

    bars(D.Multinomial(total_count=10, probs=probs))
    bars(D.OneHotCategorical(probs=probs))
    # Same samples as OneHotCategorical, but rsample() passes gradients to
    # probs as if the sample had been probs itself (the straight-through trick).
    bars(D.OneHotCategoricalStraightThrough(probs=probs))
    return gallery


@demo("One distribution, every method")
def distribution_methods(
    family: str = "Normal", loc: float = 0.0, scale: float = 1.0
) -> dict[str, Any]:
    """What a `Distribution` object can compute: density, CDF, quantiles and summaries.

    `loc` and `scale` are the two parameters of the chosen location-scale family.
    """
    families = {
        "Normal": D.Normal,
        "Laplace": D.Laplace,
        "Cauchy": D.Cauchy,
        "Gumbel": D.Gumbel,
        "LogNormal": D.LogNormal,
    }
    dist = families[family](loc, scale)
    # icdf is the quantile function: it turns uniform numbers into samples and
    # gives a plotting range that always covers the bulk of the distribution.
    p = torch.linspace(0.005, 0.995, 199)
    quantiles = dist.icdf(p)
    x = torch.linspace(float(quantiles[0]), float(quantiles[-1]), 200)
    q = torch.tensor([0.025, 0.5, 0.975])

    coin = D.Categorical(probs=torch.tensor([0.5, 0.25, 0.25]))
    return {
        "x": x,
        "pdf = exp(log_prob(x))": dist.log_prob(x).exp(),
        "cdf(x)": dist.cdf(x),
        "p": p,
        "icdf(p)": quantiles,
        "facts": {
            "distribution": repr(dist),
            "support": repr(dist.support),
            "arg_constraints": {k: repr(v) for k, v in dist.arg_constraints.items()},
            "mean": _try(lambda: dist.mean),
            "mode": _try(lambda: dist.mode),
            "variance": _try(lambda: dist.variance),
            "stddev": _try(lambda: dist.stddev),
            "entropy() in nats": _try(dist.entropy),
            # exp(entropy): the width of a uniform distribution as uncertain.
            "perplexity()": _try(dist.perplexity),
            "icdf([0.025, 0.5, 0.975])": dist.icdf(q),
            "cdf(icdf(q)) returns q": bool(torch.allclose(dist.cdf(dist.icdf(q)), q, atol=1e-5)),
            # Discrete distributions with finite support can list every outcome,
            # which gives exact expectations instead of sampled ones.
            "Categorical([.5, .25, .25]).enumerate_support()": coin.enumerate_support(),
            "its entropy(), perplexity()": (
                round(coin.entropy().item(), 4),
                round(coin.perplexity().item(), 4),
            ),
        },
    }


@demo("sample versus rsample: gradients through randomness")
def sample_vs_rsample(
    mu: float = 1.0, sigma: float = 1.0, n: int = 100, replicas: int = 500, seed: int = 0
) -> dict[str, Any]:
    """Estimate d/dmu of E[x**2] for x ~ Normal(mu, sigma) in two ways.

    The exact answer is 2*mu. `rsample` writes the sample as mu + sigma * eps,
    so autograd differentiates through it (the reparameterization trick).
    `sample` is detached; the fallback is the score-function (REINFORCE)
    estimator, which only needs `log_prob` but is much noisier.
    """
    torch.manual_seed(seed)
    f = lambda x: x**2  # noqa: E731

    # A batch of `replicas` identical parameters: one backward pass then gives
    # `replicas` independent gradient estimates, enough to see their spread.
    loc = torch.full((replicas,), mu, requires_grad=True)
    scale = torch.full((replicas,), sigma)
    dist = D.Normal(loc, scale)

    x = dist.rsample((n,))
    f(x).mean(dim=0).sum().backward()
    pathwise = loc.grad.clone()

    loc.grad = None
    y = dist.sample((n,))
    # d/dmu E[f(x)] = E[f(x) * d/dmu log p(x)]: multiply by log_prob and
    # differentiate that surrogate instead.
    (f(y) * dist.log_prob(y)).mean(dim=0).sum().backward()
    score = loc.grad.clone()

    return {
        "estimates": {"rsample (pathwise)": pathwise, "sample + log_prob (score function)": score},
        "facts": {
            "exact gradient 2 * mu": 2 * mu,
            "rsample: mean of estimates": round(pathwise.mean().item(), 3),
            "rsample: std of estimates": round(pathwise.std().item(), 3),
            "score function: mean of estimates": round(score.mean().item(), 3),
            "score function: std of estimates": round(score.std().item(), 3),
            "rsample(...).requires_grad": x.requires_grad,
            "sample(...).requires_grad": y.requires_grad,
            "Normal.has_rsample": D.Normal.has_rsample,
            # No reparameterization exists for a discrete outcome...
            "Bernoulli.has_rsample": D.Bernoulli.has_rsample,
            # ...so the relaxed and straight-through classes exist.
            "RelaxedBernoulli.has_rsample": D.RelaxedBernoulli.has_rsample,
            "OneHotCategoricalStraightThrough.has_rsample": (
                D.OneHotCategoricalStraightThrough.has_rsample
            ),
        },
    }


@demo("batch_shape, event_shape and Independent")
def shapes(batch: int = 3, event: int = 2, draws: int = 5) -> list[dict[str, Any]]:
    """How the shape of the parameters splits into batch and event dimensions.

    A sample has shape sample_shape + batch_shape + event_shape, and `log_prob`
    returns one number per batch element, summing over the event dimensions.
    Getting this wrong silently sums or broadcasts a loss the wrong way.
    """
    loc, scale = torch.zeros(batch, event), torch.ones(batch, event)
    normal = D.Normal(loc, scale)
    cases = {
        # Every element is its own 1-D distribution.
        "Normal(zeros(b, e), ones(b, e))": normal,
        # The last batch dimension becomes one e-dimensional event.
        "Independent(Normal(...), 1)": D.Independent(normal, 1),
        "Independent(Normal(...), 2)": D.Independent(normal, 2),
        "MultivariateNormal(zeros(b, e), eye(e))": D.MultivariateNormal(loc, torch.eye(event)),
        # expand adds batch dimensions without copying parameters.
        "Normal(0., 1.).expand((b, e))": D.Normal(0.0, 1.0).expand((batch, event)),
        "Categorical(probs of shape (b, e))": D.Categorical(probs=scale),
        # The same choice written as a one-hot vector is an event of size e.
        "OneHotCategorical(probs of shape (b, e))": D.OneHotCategorical(probs=scale),
        "Dirichlet(ones(b, e))": D.Dirichlet(scale),
    }
    rows = []
    for name, dist in cases.items():
        sample = dist.sample((draws,))
        rows.append(
            {
                "distribution": name,
                "batch_shape": tuple(dist.batch_shape),
                "event_shape": tuple(dist.event_shape),
                f"sample(({draws},)).shape": tuple(sample.shape),
                "log_prob(sample).shape": tuple(dist.log_prob(sample).shape),
            }
        )
    return rows


@demo("KL divergence between pairs of distributions")
def kl_matrix(samples: int = 20000, seed: int = 0) -> dict[str, Any]:
    """`kl_divergence(p, q)` for every ordered pair of a few distributions.

    KL(p || q) is the expected extra log-likelihood p's samples have under p
    compared with q. It is not symmetric, it is infinite when p puts mass where
    q has none, and PyTorch only knows closed forms for registered pairs.
    """
    torch.manual_seed(seed)
    dists = {
        "Normal(0, 1)": D.Normal(0.0, 1.0),
        "Normal(1, 2)": D.Normal(1.0, 2.0),
        "Laplace(0, 1)": D.Laplace(0.0, 1.0),
        "Gumbel(0, 1)": D.Gumbel(0.0, 1.0),
        "Cauchy(0, 1)": D.Cauchy(0.0, 1.0),
        "Uniform(-1, 1)": D.Uniform(-1.0, 1.0),
        "Exponential(1)": D.Exponential(1.0),
        "Gamma(2, 1)": D.Gamma(2.0, 1.0),
        "Beta(2, 2)": D.Beta(2.0, 2.0),
    }
    matrix: list[list[float | None]] = []
    for p in dists.values():
        row: list[float | None] = []
        for q in dists.values():
            try:
                row.append(float(kl_divergence(p, q)))
            except NotImplementedError:
                # No closed form registered for this pair of types.
                row.append(None)
        matrix.append(row)

    # Any registered value can be checked by sampling: KL = E_p[log p - log q].
    p, q = dists["Normal(0, 1)"], dists["Normal(1, 2)"]
    x = p.sample((samples,))
    monte_carlo = (p.log_prob(x) - q.log_prob(x)).mean()
    return {
        "names": list(dists),
        "matrix": matrix,
        "facts": {
            "KL(Normal(0,1) || Normal(1,2)) closed form": round(float(kl_divergence(p, q)), 4),
            "the same by Monte Carlo": round(float(monte_carlo), 4),
            "KL(Normal(1,2) || Normal(0,1))  (not symmetric)": round(float(kl_divergence(q, p)), 4),
            "pairs without a registered formula": sum(v is None for row in matrix for v in row),
            "infinite entries (p has mass outside q's support)": sum(
                v == math.inf for row in matrix for v in row if v is not None
            ),
        },
    }


class FoldedNormal(D.HalfNormal):
    """A HalfNormal under another name.

    The custom-KL demo registers a formula for this subclass, so that lookups
    for the built-in classes stay exactly as PyTorch ships them.
    """


@demo("register_kl: teaching kl_divergence a new pair")
def custom_kl(scale: float = 1.0, rate: float = 1.5, samples: int = 50000) -> dict[str, Any]:
    """Register a closed-form KL(FoldedNormal || Exponential) and check it by sampling."""
    torch.manual_seed(0)
    p, q = FoldedNormal(scale), D.Exponential(rate)

    try:
        kl_divergence(D.HalfNormal(scale), q)
        builtin = "implemented"
    except NotImplementedError as err:
        builtin = "NotImplementedError: " + str(err)

    # The decorator stores the function in a registry keyed by the two types.
    # Registering the same pair again replaces the entry, so re-running is safe.
    @register_kl(FoldedNormal, D.Exponential)
    def _kl_foldednormal_exponential(p: FoldedNormal, q: D.Exponential) -> torch.Tensor:
        # KL = -H(p) - E_p[log q(x)], with E_p[x] = scale * sqrt(2 / pi).
        return -p.entropy() - q.rate.log() + q.rate * p.scale * math.sqrt(2 / math.pi)

    x = p.sample((samples,))
    monte_carlo = (p.log_prob(x) - q.log_prob(x)).mean()
    return {
        "kl_divergence(HalfNormal, Exponential)": builtin,
        "kl_divergence(FoldedNormal, Exponential) after register_kl": round(
            float(kl_divergence(p, q)), 4
        ),
        "Monte Carlo estimate": round(float(monte_carlo), 4),
        # Lookup uses the most specific registered pair of (super)classes, so
        # the subclass still finds the built-in HalfNormal/HalfNormal formula.
        "kl_divergence(FoldedNormal(1), HalfNormal(2))": round(
            float(kl_divergence(FoldedNormal(1.0), D.HalfNormal(2.0))), 4
        ),
    }


@demo("Transforms of one variable")
def scalar_transforms(shift: float = 0.0, stretch: float = 2.0) -> dict[str, Any]:
    """Each scalar transform as a curve, with the log-Jacobian it reports.

    A transform is an invertible function that knows `log_abs_det_jacobian`,
    the term that keeps densities normalized when a variable is changed.
    `shift` and `stretch` parameterize the AffineTransform.
    """
    x = torch.linspace(-3, 3, 121)
    positive = torch.linspace(0.05, 3, 121)
    t = transforms
    cases: dict[str, tuple[transforms.Transform, torch.Tensor]] = {
        "identity_transform": (t.identity_transform, x),
        f"AffineTransform({shift}, {stretch})": (t.AffineTransform(shift, stretch), x),
        "ExpTransform()": (t.ExpTransform(), x),
        "SigmoidTransform()": (t.SigmoidTransform(), x),
        "TanhTransform()": (t.TanhTransform(), x),
        # A smooth map to the positive numbers that does not explode like exp.
        "SoftplusTransform()": (t.SoftplusTransform(), x),
        # Defined on the positive numbers only.
        "PowerTransform(2.0)": (t.PowerTransform(torch.tensor(2.0)), positive),
        # Any distribution's CDF maps its samples to uniform numbers.
        "CumulativeDistributionTransform(Normal(0, 1))": (
            t.CumulativeDistributionTransform(D.Normal(0.0, 1.0)),
            x,
        ),
        # tanh rounds to exactly 1.0 in float32 once its input passes about 9,
        # and the inverse of 1.0 is inf: with a large stretch the round trip
        # in the table breaks. Transforms take cache_size=1 to return the
        # remembered input instead of recomputing such an unstable inverse.
        "ComposeTransform([Affine, Tanh])": (
            t.ComposeTransform([t.AffineTransform(shift, stretch), t.TanhTransform()]),
            x,
        ),
        # .inv is itself a transform; here the logarithm.
        "ExpTransform().inv": (t.ExpTransform().inv, positive),
        # Not a bijection: two inputs share an output, so there is no Jacobian term.
        "AbsTransform()": (t.AbsTransform(), x),
    }
    curves, rows = {}, []
    for name, (transform, grid) in cases.items():
        y = transform(grid)
        log_det = (
            transform.log_abs_det_jacobian(grid, y)
            if transform.bijective
            else torch.full_like(grid, torch.nan)
        )
        curves[name] = {"x": grid, "y": y, "log|dy/dx|": log_det}
        rows.append(
            {
                "transform": name,
                "domain": repr(transform.domain),
                "codomain": repr(transform.codomain),
                "bijective": transform.bijective,
                "max |inv(y) - x|": float((transform.inv(y) - grid).abs().max())
                if transform.bijective
                else None,
            }
        )
    return {"curves": curves, "rows": rows}


@demo("Transforms of vectors and matrices")
def structured_transforms(seed: int = 0) -> list[dict[str, Any]]:
    """Transforms that map unconstrained numbers onto structured objects.

    Optimizers work on unconstrained real numbers; these maps let them
    parameterize probability vectors, covariance matrices and correlation
    matrices, with the output constraint checked for each.
    """
    g = torch.Generator().manual_seed(seed)
    v, m = torch.randn(3, generator=g), torch.randn(3, 3, generator=g)
    t = transforms
    cases = [
        # (name, transform, input, constraint the output must satisfy)
        ("SoftmaxTransform()", t.SoftmaxTransform(), v, constraints.simplex),
        # 3 numbers -> 4 probabilities, and unlike softmax it is invertible.
        ("StickBreakingTransform()", t.StickBreakingTransform(), v, constraints.simplex),
        ("LowerCholeskyTransform()", t.LowerCholeskyTransform(), m, constraints.lower_cholesky),
        (
            "PositiveDefiniteTransform()",
            t.PositiveDefiniteTransform(),
            m,
            constraints.positive_definite,
        ),
        # 3 numbers -> the Cholesky factor of a 3x3 correlation matrix.
        ("CorrCholeskyTransform()", t.CorrCholeskyTransform(), v, constraints.corr_cholesky),
        ("ReshapeTransform((9,), (3, 3))", t.ReshapeTransform((9,), (3, 3)), m.flatten(), None),
        # Different transforms on slices of one vector...
        (
            "CatTransform([Exp, identity], lengths=[2, 1])",
            t.CatTransform([t.ExpTransform(), t.identity_transform], dim=0, lengths=[2, 1]),
            v,
            constraints.cat([constraints.positive, constraints.real], dim=0, lengths=[2, 1]),
        ),
        # ...or on the rows of a stack.
        (
            "StackTransform([Exp, Sigmoid, identity])",
            t.StackTransform([t.ExpTransform(), t.SigmoidTransform(), t.identity_transform], dim=0),
            m,
            constraints.stack(
                [constraints.positive, constraints.unit_interval, constraints.real], dim=0
            ),
        ),
        # Sums the log-Jacobian over the last dimension: one term per row.
        (
            "IndependentTransform(ExpTransform(), 1)",
            t.IndependentTransform(t.ExpTransform(), 1),
            m,
            constraints.independent(constraints.positive, 1),
        ),
    ]
    rows = []
    for name, transform, value, constraint in cases:
        out = transform(value)
        try:
            log_det_shape: Any = tuple(transform.log_abs_det_jacobian(value, out).shape)
        except NotImplementedError:
            log_det_shape = "n/a"
        rows.append(
            {
                "transform": name,
                "input shape": tuple(value.shape),
                "output shape": tuple(out.shape),
                "bijective": transform.bijective,
                "log|det J| shape": log_det_shape,
                "output satisfies": "-" if constraint is None else repr(constraint),
                "check": "-" if constraint is None else bool(constraint.check(out).all()),
                "output": out,
            }
        )
    return rows


@demo("TransformedDistribution: pushing a density through a transform")
def transformed_distribution(loc: float = 0.0, scale: float = 0.5) -> dict[str, Any]:
    """Build new distributions from a base distribution and a list of transforms.

    Sampling applies the transforms; `log_prob` inverts them and subtracts the
    log-Jacobian. Normal + exp must therefore reproduce LogNormal exactly.
    """
    base = D.Normal(loc, scale)
    exp_of_normal = D.TransformedDistribution(base, [transforms.ExpTransform()])
    reference = D.LogNormal(loc, scale)
    y = torch.linspace(0.02, 5, 200)

    # A tanh-squashed normal: the action distribution of many RL policies,
    # which need samples (and gradients) inside (-1, 1).
    squashed = D.TransformedDistribution(base, [transforms.TanhTransform()])
    u = torch.linspace(-0.995, 0.995, 200)

    # The docs' example: a logistic distribution from uniform noise.
    logistic = D.TransformedDistribution(
        D.Uniform(0.0, 1.0),
        [transforms.SigmoidTransform().inv, transforms.AffineTransform(loc, scale)],
    )
    z = torch.linspace(loc - 8 * scale, loc + 8 * scale, 200)

    # The change-of-variables rule written out by hand for one point.
    point = torch.tensor(1.7)
    by_hand = base.log_prob(point.log()) - point.log()
    return {
        "curves": {
            "exp(Normal): TransformedDistribution": {"x": y, "y": exp_of_normal.log_prob(y).exp()},
            "LogNormal (built in)": {"x": y, "y": reference.log_prob(y).exp()},
            "tanh(Normal)": {"x": u, "y": squashed.log_prob(u).exp()},
            "Logistic = affine(logit(Uniform))": {"x": z, "y": logistic.log_prob(z).exp()},
        },
        "facts": {
            "max |log_prob difference| to LogNormal": float(
                (exp_of_normal.log_prob(y) - reference.log_prob(y)).abs().max()
            ),
            "log_prob(1.7)": round(float(exp_of_normal.log_prob(point)), 5),
            "base.log_prob(log 1.7) - log 1.7": round(float(by_hand), 5),
            "support of exp(Normal)": repr(exp_of_normal.support),
            "support of tanh(Normal)": repr(squashed.support),
            "has_rsample (inherited from the base)": squashed.has_rsample,
            # cdf and icdf are pushed through monotone transforms too.
            "logistic.cdf(loc)": round(float(logistic.cdf(torch.tensor(loc))), 4),
            "logistic.icdf(0.5) == loc": bool(
                torch.isclose(logistic.icdf(torch.tensor(0.5)), torch.tensor(loc), atol=1e-5)
            ),
        },
    }


@demo("Constraints and the constraint registry")
def constraints_and_registry() -> dict[str, Any]:
    """What each constraint accepts, and which transform reaches it from the reals.

    `transform_to(c)` returns some map from unconstrained numbers into `c`
    (good for optimization); `biject_to(c)` returns an invertible one with a
    Jacobian (needed when the density itself is transformed).
    """
    c = constraints
    probe = torch.tensor([-1.5, 0.0, 0.5, 1.0, 3.0])
    scalar = {
        "real": c.real,
        "positive": c.positive,
        "nonnegative": c.nonnegative,
        "unit_interval": c.unit_interval,
        "interval(-1, 2)": c.interval(-1.0, 2.0),
        "half_open_interval(0, 1)": c.half_open_interval(0.0, 1.0),
        "greater_than(1)": c.greater_than(1.0),
        "greater_than_eq(1)": c.greater_than_eq(1.0),
        "less_than(0)": c.less_than(0.0),
        "boolean": c.boolean,
        "nonnegative_integer": c.nonnegative_integer,
        "positive_integer": c.positive_integer,
        "integer_interval(0, 3)": c.integer_interval(0, 3),
    }
    structured = {
        "simplex": c.simplex,
        "one_hot": c.one_hot,
        "multinomial(5)": c.multinomial(5),
        "real_vector": c.real_vector,
        "independent(positive, 1)": c.independent(c.positive, 1),
        "lower_triangular": c.lower_triangular,
        "lower_cholesky": c.lower_cholesky,
        "corr_cholesky": c.corr_cholesky,
        "square": c.square,
        "symmetric": c.symmetric,
        "positive_semidefinite": c.positive_semidefinite,
        "positive_definite": c.positive_definite,
    }

    def lookup(registry: ConstraintRegistry, constraint: constraints.Constraint) -> str:
        try:
            found = registry(constraint)
        except NotImplementedError:
            return "-"  # nothing registered, e.g. for discrete sets
        parts = found.parts if isinstance(found, transforms.ComposeTransform) else [found]
        return " -> ".join(type(p).__name__ for p in parts) or "identity"

    rows = []
    for name, constraint in (scalar | structured).items():
        row = {"constraint": name}
        if name in scalar:
            row["accepts of [-1.5, 0, 0.5, 1, 3]"] = [
                v for v, ok in zip(probe.tolist(), constraint.check(probe), strict=True) if ok
            ]
        else:
            row["accepts of [-1.5, 0, 0.5, 1, 3]"] = f"event_dim {constraint.event_dim}"
        row["transform_to"] = lookup(transform_to, constraint)
        row["biject_to"] = lookup(biject_to, constraint)
        rows.append(row)

    # A private registry, so the global biject_to / transform_to stay untouched.
    # The softplus alternative to the default exp is a common stability tweak.
    mine = ConstraintRegistry()
    mine.register(c.positive, lambda constraint: transforms.SoftplusTransform())
    unconstrained = torch.tensor([-20.0, 0.0, 20.0])

    simplex_point = torch.tensor([0.2, 0.3, 0.5])
    uniform = D.Uniform(0.0, 1.0)
    gmm = D.MixtureSameFamily(D.Categorical(torch.ones(2)), D.Normal(torch.zeros(2), 1.0))
    return {
        "rows": rows,
        "facts": {
            "simplex.check([0.2, 0.3, 0.5])": bool(c.simplex.check(simplex_point)),
            "simplex.check([0.2, 0.3, 0.6])": bool(c.simplex.check(simplex_point + 0.1 / 3)),
            "transform_to(positive)([-20, 0, 20])": transform_to(c.positive)(unconstrained),
            "my registry: positive -> softplus": mine(c.positive)(unconstrained),
            "Normal.arg_constraints": {k: repr(v) for k, v in D.Normal.arg_constraints.items()},
            # Some supports depend on the parameters (how many categories?), so
            # the class can only say "dependent"; an instance gives the real one.
            "is_dependent(Categorical.support)": c.is_dependent(D.Categorical.support),
            "is_dependent(Normal.support)": c.is_dependent(D.Normal.support),
            "Categorical(probs=ones(3)).support": repr(D.Categorical(torch.ones(3)).support),
            "is_dependent(constraints.dependent)": c.is_dependent(c.dependent),
            "Uniform(0, 1).arg_constraints": {
                k: repr(v) for k, v in uniform.arg_constraints.items()
            },
            "MixtureSameFamily(...).support": repr(gmm.support),
            "isinstance(that, MixtureSameFamilyConstraint)": isinstance(
                gmm.support, c.MixtureSameFamilyConstraint
            ),
            "isinstance(constraints.positive, Constraint)": isinstance(c.positive, c.Constraint),
        },
    }


@demo("MixtureSameFamily: a weighted sum of components")
def mixture(weight: float = 0.3, separation: float = 3.0, n: int = 2000) -> dict[str, Any]:
    """A two-component Gaussian mixture: its density, its parts and its samples.

    The mixture marginalizes the hidden component choice inside `log_prob`
    (a logsumexp over components), which is exactly the likelihood that EM or
    gradient descent maximizes when fitting clusters.
    """
    torch.manual_seed(0)
    weights = torch.tensor([weight, 1 - weight])
    locs = torch.tensor([-separation / 2, separation / 2])
    scales = torch.tensor([0.5, 1.0])
    # The rightmost batch dimension of the component distribution indexes the
    # components; the Categorical says how often each is picked.
    components = D.Normal(locs, scales)
    gmm = D.MixtureSameFamily(D.Categorical(probs=weights), components)

    x = torch.linspace(float(locs[0]) - 3, float(locs[1]) + 4, 300)
    parts = components.log_prob(x[:, None]).exp() * weights
    by_hand = torch.logsumexp(weights.log() + components.log_prob(x[:, None]), dim=1)

    # Components can be multivariate: wrap them in Independent first.
    blobs = D.MixtureSameFamily(
        D.Categorical(probs=weights),
        D.Independent(D.Normal(torch.stack([locs, locs.flip(0)], dim=1), 0.5), 1),
    )
    return {
        "x": x,
        "curves": {
            "mixture density": gmm.log_prob(x).exp(),
            f"{weight:.2f} x component 0": parts[:, 0],
            f"{1 - weight:.2f} x component 1": parts[:, 1],
        },
        "samples": gmm.sample((n,)),
        "facts": {
            "batch_shape, event_shape": (tuple(gmm.batch_shape), tuple(gmm.event_shape)),
            "mean (weights @ component means)": round(float(gmm.mean), 4),
            "variance": round(float(gmm.variance), 4),
            "log_prob equals logsumexp over components": bool(
                torch.allclose(gmm.log_prob(x), by_hand, atol=1e-5)
            ),
            "has_rsample": gmm.has_rsample,
            "2-D mixture: batch_shape, event_shape": (
                tuple(blobs.batch_shape),
                tuple(blobs.event_shape),
            ),
            "2-D mixture: sample((4,)).shape": tuple(blobs.sample((4,)).shape),
        },
    }


@demo("validate_args: catching bad parameters and bad values")
def validate_args() -> dict[str, Any]:
    """What argument validation catches, and what happens without it.

    Validation is on by default and costs a few checks per call. Turning it
    off saves that time but turns mistakes into silent NaNs or wrong numbers.
    """
    out: dict[str, Any] = {}
    # The default is process-wide and other libraries change it: importing
    # torchrl switches it off, because its own distributions fail the checks.
    # So record what it was, switch it on for this demo, and put it back after.
    was_on = _validation_is_on()
    out["validation on when the demo started"] = was_on
    D.Distribution.set_default_validate_args(True)
    try:
        out.update(_validation_cases())
    finally:
        D.Distribution.set_default_validate_args(was_on)
    out["default restored"] = _validation_is_on() == was_on
    return out


def _validation_is_on() -> bool:
    """Whether the process-wide default validates, found by trying it: torch has
    a setter for the default but no public getter."""
    try:
        D.Normal(0.0, -1.0)
    except ValueError:
        return True
    return False


def _validation_cases() -> dict[str, Any]:
    """The cases of validate_args, run while the default is on."""
    out: dict[str, Any] = {}
    try:
        D.Normal(0.0, -1.0)
    except ValueError as err:
        out["Normal(0, -1)"] = "ValueError: " + str(err).split(", but")[0]
    try:
        D.Beta(2.0, 2.0).log_prob(torch.tensor(1.5))
    except ValueError as err:
        out["Beta(2, 2).log_prob(1.5)"] = "ValueError: " + str(err).split(", but")[0]

    # Per object: validate_args=False skips both checks.
    unchecked = D.Normal(0.0, -1.0, validate_args=False)
    out["Normal(0, -1, validate_args=False).log_prob(0)"] = unchecked.log_prob(torch.tensor(0.0))
    out["Beta(2, 2, validate_args=False).log_prob(1.5)"] = D.Beta(
        2.0, 2.0, validate_args=False
    ).log_prob(torch.tensor(1.5))
    # A value outside the support that gives a finite, meaningless number.
    out["Exponential(1, validate_args=False).log_prob(-2)"] = D.Exponential(
        1.0, validate_args=False
    ).log_prob(torch.tensor(-2.0))

    # Process-wide default, e.g. to switch all checks off for a production run.
    # (Running Python with -O switches it off too.)
    D.Distribution.set_default_validate_args(False)
    out["after set_default_validate_args(False): Normal(0, -1)"] = repr(D.Normal(0.0, -1.0))
    return out


@demo("probs or logits, and other helpers")
def probs_and_logits() -> dict[str, Any]:
    """The two ways to parameterize discrete distributions, and `distributions.utils`.

    Networks output unbounded scores (logits). Passing them as `logits=` lets
    the distribution work in log space, which avoids the overflow and log(0)
    that an explicit softmax followed by `probs=` invites.
    """
    scores = torch.tensor([1.0, 2.0, 3.0])
    by_logits = D.Categorical(logits=scores)
    by_probs = D.Categorical(probs=scores)  # unnormalized probs are normalized

    binary = torch.tensor([0.2, 0.8])
    lower = vec_to_tril_matrix(torch.arange(1.0, 7.0))
    return {
        "Categorical(logits=[1, 2, 3]).probs  (softmax)": by_logits.probs,
        "Categorical(probs=[1, 2, 3]).probs  (divided by the sum)": by_probs.probs,
        # logits are stored normalized, so that they are log-probabilities.
        "Categorical(logits=[1, 2, 3]).logits": by_logits.logits,
        "Bernoulli(logits=0).probs": D.Bernoulli(logits=0.0).probs,
        # Extreme logits stay finite in log space where probs would round to 0.
        "Bernoulli(logits=-200).log_prob(1)": D.Bernoulli(logits=-200.0).log_prob(
            torch.tensor(1.0)
        ),
        "probs_to_logits([.2, .8])  (log)": probs_to_logits(binary),
        "probs_to_logits([.2, .8], is_binary=True)  (log-odds)": probs_to_logits(
            binary, is_binary=True
        ),
        "logits_to_probs([0, 1])  (softmax)": logits_to_probs(torch.tensor([0.0, 1.0])),
        "logits_to_probs([0, 1], is_binary=True)  (sigmoid)": logits_to_probs(
            torch.tensor([0.0, 1.0]), is_binary=True
        ),
        # Keeps probabilities a hair away from 0 and 1 so their logs are finite.
        "clamp_probs([0, 1])": clamp_probs(torch.tensor([0.0, 1.0])),
        # How every distribution makes its parameters the same shape.
        "broadcast_all(1.0, zeros(3), zeros(2, 1)) shapes": [
            tuple(t.shape) for t in broadcast_all(1.0, torch.zeros(3), torch.zeros(2, 1))
        ],
        "vec_to_tril_matrix([1..6])": lower,
        "tril_matrix_to_vec(that)": tril_matrix_to_vec(lower),
    }


class GammaModel(nn.Module):
    """A Gamma distribution with learnable parameters.

    The optimizer sees two unconstrained numbers; `transform_to` maps them to
    the positive values Gamma requires, so no step can leave the valid region.
    """

    def __init__(self) -> None:
        super().__init__()
        self.raw = nn.Parameter(torch.zeros(2))
        self.to_positive = transform_to(D.Gamma.arg_constraints["concentration"])

    def distribution(self) -> D.Gamma:
        concentration, rate = self.to_positive(self.raw)
        return D.Gamma(concentration, rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.distribution().log_prob(x)


@demo("Fitting parameters by maximizing log_prob")
def fit_by_maximum_likelihood(
    steps: int = 300,
    lr: float = 0.05,
    n: int = 500,
    concentration: float = 3.0,
    rate: float = 2.0,
    seed: int = 0,
    writer: Any = None,
) -> Iterator[Step]:
    """Recover the parameters of a Gamma distribution from `n` samples.

    Maximum likelihood is gradient descent on -mean(log_prob(data)). Each
    yielded step carries the current parameter estimates in `metrics`.
    """
    torch.manual_seed(seed)
    data = D.Gamma(concentration, rate).sample((n,))
    model = GammaModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def estimate(index: int):
        return lambda out, target: float(model.to_positive(model.raw.detach())[index])

    yield from fit(
        model,
        # The model returns log-likelihoods; the "target" is the data itself.
        lambda log_prob, _: -log_prob.mean(),
        optimizer,
        full_batch(data, data),
        steps=steps,
        metrics={"concentration": estimate(0), "rate": estimate(1)},
        writer=writer,
        device="cpu",
    )
