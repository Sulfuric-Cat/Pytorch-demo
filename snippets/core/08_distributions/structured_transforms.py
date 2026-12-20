"""Transforms of vectors and matrices

From torch-tour core/08, Probability distributions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t08_distributions.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.distributions import constraints, transforms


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


if __name__ == "__main__":
    from pprint import pprint

    pprint(structured_transforms())
