"""Low-precision functions: grouped_mm and scaled_mm

From torch-tour core/21, Activations, normalization, dropout and linear layers. Runs on its own; needs torch.

Generated from src/torch_tour/core/t21_activations_norms.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def low_precision_matmul(seed: int = 0) -> dict[str, Any]:
    """Matrix products for mixture-of-experts layers and for 8-bit floats.

    `grouped_mm` multiplies jagged groups of rows by one weight matrix per
    group in a single call. `scaled_mm` multiplies matrices stored in an 8-bit
    float format together with the scale factors that decode them. Both exist
    for GPU kernels; each part below is tried on this machine and reports the
    library's own error when the device cannot run it.
    """
    g = torch.Generator().manual_seed(seed)
    out: dict[str, Any] = {
        "ScalingType members": list(F.ScalingType.__members__),
        "SwizzleType members": list(F.SwizzleType.__members__),
    }

    def attempt(label: str, fn: Any) -> Any:
        # These kernels are only implemented for some devices and layouts. A
        # study app reports that instead of failing.
        try:
            return fn()
        except (RuntimeError, NotImplementedError, ValueError) as err:
            # The first sentence of the library's message names the missing backend.
            reason = str(err).splitlines()[0].split(". ")[0][:160]
            out[label] = f"not available here: {reason}"
            return None

    # --- grouped_mm: 12 tokens routed to 3 experts (3, 4 and 5 tokens each) ---
    tokens = torch.randn(12, 8, generator=g)
    experts = torch.randn(3, 8, 4, generator=g)
    # offs[i] is where group i ENDS; the kernel requires int32.
    offs = torch.tensor([3, 7, 12], dtype=torch.int32)
    grouped = attempt("grouped_mm", lambda: F.grouped_mm(tokens, experts, offs=offs))
    if grouped is not None:
        by_loop = torch.cat(
            [tokens[:3] @ experts[0], tokens[3:7] @ experts[1], tokens[7:] @ experts[2]]
        )
        out["grouped_mm"] = f"ran on {tokens.device.type}, output {tuple(grouped.shape)}"
        out["grouped_mm == per-expert loop"] = bool(torch.allclose(grouped, by_loop, atol=1e-5))
    batched = attempt(
        "grouped_mm with 3-D operands",
        lambda: F.grouped_mm(torch.randn(3, 4, 8, generator=g), experts),
    )
    if batched is not None:
        out["grouped_mm with 3-D operands"] = f"output {tuple(batched.shape)} (same as bmm)"

    # --- scaled_mm: quantize to float8 with one scale per tensor, then multiply ---
    # 16x16 on purpose: the grouped and block-wise kernels want sizes divisible by 16.
    a, b = torch.randn(16, 16, generator=g), torch.randn(16, 16, generator=g)
    f8 = torch.float8_e4m3fn
    top = torch.finfo(f8).max
    # Scale so that the largest entry lands on the largest representable value.
    scale_a, scale_b = a.abs().max() / top, b.abs().max() / top
    a8, b8 = (a / scale_a).to(f8), (b / scale_b).to(f8)
    out["float8_e4m3fn: bytes per element, max, eps"] = (
        a8.element_size(),
        top,
        torch.finfo(f8).eps,
    )
    exact = a @ b
    tensor_wise = attempt(
        "scaled_mm (TensorWise)",
        lambda: F.scaled_mm(
            a8,
            b8,
            scale_a,
            F.ScalingType.TensorWise,
            scale_b,
            F.ScalingType.TensorWise,
            swizzle_a=F.SwizzleType.NO_SWIZZLE,
            swizzle_b=F.SwizzleType.NO_SWIZZLE,
            output_dtype=torch.float32,
        ),
    )
    if tensor_wise is not None:
        out["scaled_mm (TensorWise)"] = f"ran on {a.device.type}, output {tuple(tensor_wise.shape)}"
        out["scaled_mm max error vs float32 matmul"] = float((tensor_wise - exact).abs().max())
        out["largest entry of the float32 result"] = float(exact.abs().max())
    # One scale per row of a and per column of b: outliers in one row no longer
    # cost precision everywhere else.
    row_a = a.abs().amax(dim=1, keepdim=True) / top
    col_b = b.abs().amax(dim=0, keepdim=True) / top
    row_wise = attempt(
        "scaled_mm (RowWise)",
        lambda: F.scaled_mm(
            (a / row_a).to(f8),
            (b / col_b).to(f8),
            row_a,
            F.ScalingType.RowWise,
            col_b,
            F.ScalingType.RowWise,
            output_dtype=torch.float32,
        ),
    )
    if row_wise is not None:
        out["scaled_mm (RowWise)"] = f"ran, max error {float((row_wise - exact).abs().max()):.3f}"

    args = (a8, b8, scale_a, F.ScalingType.TensorWise, scale_b, F.ScalingType.TensorWise)
    added = attempt("scaled_addmm", lambda: F.scaled_addmm(torch.zeros(16, 16), *args))
    if added is not None:
        out["scaled_addmm"] = f"ran, output {tuple(added.shape)}"
    accumulator = torch.zeros(16, 16)
    in_place = attempt("scaled_addmm_", lambda: F.scaled_addmm_(accumulator, *args))
    if in_place is not None:
        out["scaled_addmm_"] = f"ran in place: {in_place is accumulator}"
    half = torch.tensor([8, 16], dtype=torch.int32)
    scaled_grouped = attempt(
        "scaled_grouped_mm",
        lambda: F.scaled_grouped_mm(*args, offs=half, output_dtype=torch.bfloat16),
    )
    if scaled_grouped is not None:
        out["scaled_grouped_mm"] = f"ran, output {tuple(scaled_grouped.shape)}"
    return out


if __name__ == "__main__":
    from pprint import pprint

    pprint(low_precision_matmul())
