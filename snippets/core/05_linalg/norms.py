"""Vector and matrix norms

From torch-tour core/05, Linear algebra. Runs on its own; needs torch.

Generated from src/torch_tour/core/t05_linalg.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch

LA = torch.linalg


def norms(points: int = 200) -> dict[str, Any]:
    """`vector_norm`, `matrix_norm` and the `norm` that picks between them.

    Prefer the two explicit functions: `norm` treats a 2-D input as a vector for
    the default order but as a matrix once `ord` is given, which is easy to misread.
    """
    v = torch.tensor([3.0, -4.0, 0.0])
    m = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    vector = {
        "ord=2 (default)": LA.vector_norm(v).item(),
        "ord=1": LA.vector_norm(v, ord=1).item(),
        "ord=inf": LA.vector_norm(v, ord=torch.inf).item(),
        "ord=-inf": LA.vector_norm(v, ord=-torch.inf).item(),
        # ord=0 counts the nonzero entries. It is not a norm, but it is what
        # "sparsity" means.
        "ord=0": LA.vector_norm(v, ord=0).item(),
        "ord=3": round(LA.vector_norm(v, ord=3).item(), 4),
    }
    matrix = {
        # Frobenius: the 2-norm of the entries, as if the matrix were a vector.
        "ord='fro' (default)": round(LA.matrix_norm(m).item(), 4),
        # Nuclear: the sum of the singular values.
        "ord='nuc'": round(LA.matrix_norm(m, ord="nuc").item(), 4),
        # Spectral: the largest singular value, the most the matrix can stretch a vector.
        "ord=2": round(LA.matrix_norm(m, ord=2).item(), 4),
        "ord=-2": round(LA.matrix_norm(m, ord=-2).item(), 4),
        # 1 and inf are the largest absolute column sum and row sum.
        "ord=1": LA.matrix_norm(m, ord=1).item(),
        "ord=inf": LA.matrix_norm(m, ord=torch.inf).item(),
    }
    dispatch = {
        "norm(m) == matrix_norm(m, 'fro')": bool(LA.norm(m) == LA.matrix_norm(m)),
        "norm(m, ord=2) == matrix_norm(m, 2)": bool(LA.norm(m, ord=2) == LA.matrix_norm(m, ord=2)),
        # vector_norm flattens whatever it gets unless told a dim.
        "vector_norm(m, ord=2) == Frobenius": bool(
            torch.isclose(LA.vector_norm(m, ord=2), LA.matrix_norm(m))
        ),
        "vector_norm(m, dim=1)": LA.vector_norm(m, dim=1).tolist(),
    }
    # The unit "circle" of each p-norm: scale directions so that their norm is 1.
    angle = torch.linspace(0, 2 * torch.pi, points)
    direction = torch.stack([angle.cos(), angle.sin()], dim=1)
    balls = {}
    for p in (0.5, 1.0, 2.0, 4.0, torch.inf):
        unit = direction / LA.vector_norm(direction, ord=p, dim=1, keepdim=True)
        balls[f"p = {p:g}"] = (unit[:, 0], unit[:, 1])
    return {"vector_norm": vector, "matrix_norm": matrix, "norm": dispatch, "unit balls": balls}


if __name__ == "__main__":
    from pprint import pprint

    pprint(norms())
