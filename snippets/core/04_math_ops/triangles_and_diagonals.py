"""Triangles, diagonals and blocks

From torch-tour core/04, Elementwise math, broadcasting and reductions. Runs on its own; needs torch.

Generated from src/torch_tour/core/t04_math_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import torch


def triangles_and_diagonals(offset: int = 0) -> dict[str, torch.Tensor]:
    """Take a matrix apart by diagonal, and build matrices from diagonals and blocks."""
    m = torch.arange(1, 17).reshape(4, 4)
    v = torch.tensor([1, 2, 3])
    return {
        "m": m,
        # tril/triu keep one triangle and zero the rest. The offset moves the
        # boundary: positive is above the main diagonal.
        f"tril(m, {offset})": torch.tril(m, offset),
        f"triu(m, {offset})": torch.triu(m, offset),
        # diagonal reads a diagonal (as a view); diag does the same for a matrix...
        f"diagonal(m, {offset})": torch.diagonal(m, offset),
        f"diag(m, {offset})": torch.diag(m, offset),
        # ...and for a vector it builds the matrix with that diagonal.
        f"diag(v, {offset})": torch.diag(v, offset),
        # diagflat flattens its input first, so it always builds a matrix.
        "diagflat([[1, 2], [3, 4]])": torch.diagflat(torch.tensor([[1, 2], [3, 4]])),
        # diag_embed treats the last dimension as a diagonal and keeps the
        # leading ones as batch: here two 3 x 3 matrices, drawn stacked.
        "diag_embed([[1, 2, 3], [4, 5, 6]])": torch.diag_embed(
            torch.tensor([[1, 2, 3], [4, 5, 6]])
        ),
        "trace(m)": torch.trace(m),
        # block_diag places matrices along the diagonal of a larger one.
        "block_diag(ones(2, 2), [[7]], v)": torch.block_diag(
            torch.ones(2, 2, dtype=torch.int64), torch.tensor([[7]]), v
        ),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(triangles_and_diagonals())
