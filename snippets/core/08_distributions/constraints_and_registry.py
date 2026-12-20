"""Constraints and the constraint registry

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributions as D
from torch.distributions import constraints, transforms
from torch.distributions.constraint_registry import ConstraintRegistry, biject_to, transform_to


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(constraints_and_registry())
