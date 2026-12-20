"""Forward mode and vmap support: setup_context, jvp, generate_vmap_rule

From torch-tour core/15, Custom Function and gradient checking. Runs on its own; needs torch.

Generated from src/torch_tour/core/t15_custom_function.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import torch
import torch.autograd.forward_ad as fwAD
from torch.autograd import Function
from torch.autograd.gradcheck import gradcheck


def _error(fn: Callable[[], Any]) -> str:
    """Call `fn` and return the error it raises as text, exactly as torch words it."""
    try:
        fn()
    except Exception as err:
        return f"{type(err).__name__}: {err}"
    return "no error"


def transforms_support() -> dict[str, Any]:
    """What a Function needs before forward-mode AD and `torch.func` accept it.

    `torch.func` transforms require the newer layout: `forward` without `ctx`
    and a separate `setup_context`. Forward mode needs a `jvp` staticmethod,
    and `vmap` needs either `generate_vmap_rule = True` or a `vmap` staticmethod.
    """
    seen: dict[str, Any] = {}

    class OldStyle(Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x**3

        @staticmethod
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            return grad_output * 3 * x**2

    class Cube(Function):
        # The Function is built from torch operations only, so torch can derive
        # its batching rule by vmapping forward, backward and jvp themselves.
        generate_vmap_rule = True

        @staticmethod
        def forward(x):
            return x**3

        @staticmethod
        def setup_context(ctx, inputs, output):
            (x,) = inputs
            ctx.save_for_backward(x)
            # jvp reads ctx.saved_tensors too, but only finds what was also
            # saved for forward mode.
            ctx.save_for_forward(x)

        @staticmethod
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            return grad_output * 3 * x**2

        @staticmethod
        def jvp(ctx, x_tangent):
            (x,) = ctx.saved_tensors
            # Forward mode pushes a tangent through: dy = 3x² · dx.
            return x_tangent * 3 * x**2

    class CubeManualVmap(Function):
        @staticmethod
        def forward(x):
            return x**3

        @staticmethod
        def setup_context(ctx, inputs, output):
            ctx.save_for_backward(*inputs)

        @staticmethod
        def backward(ctx, grad_output):
            (x,) = ctx.saved_tensors
            return grad_output * 3 * x**2

        @staticmethod
        def vmap(info, in_dims, x):
            # A hand-written batching rule: x arrives with its batch dimension
            # at in_dims[0]. Return the output and where its batch dimension is.
            seen["vmap info"] = f"batch_size={info.batch_size}, in_dims={in_dims}"
            return CubeManualVmap.apply(x), in_dims[0]

    class NoVmapRule(CubeManualVmap):
        vmap = Function.vmap

    x = torch.tensor([1.0, 2.0], dtype=torch.float64)
    ones = torch.ones_like(x)
    batch = torch.arange(6.0, dtype=torch.float64).reshape(3, 2)
    with warnings.catch_warnings():
        # torch loads forward-mode decompositions through a deprecated internal
        # path the first time a dual tensor is made; that is not our warning.
        warnings.simplefilter("ignore", FutureWarning)
        with fwAD.dual_level():
            dual = fwAD.make_dual(x, ones)
            tangent = fwAD.unpack_dual(Cube.apply(dual)).tangent
        func_jvp = torch.func.jvp(Cube.apply, (x,), (ones,))[1]
        results = {
            "errors": {
                "torch.func.vmap over a Function with forward(ctx, ...)": _error(
                    lambda: torch.func.vmap(OldStyle.apply)(x)
                ),
                "vmap with neither generate_vmap_rule nor vmap": _error(
                    lambda: torch.func.vmap(NoVmapRule.apply)(x)
                ),
                "forward mode without a jvp staticmethod": _error(
                    lambda: torch.func.jvp(CubeManualVmap.apply, (x,), (ones,))
                ),
            },
            "forward-mode tangent through Cube.jvp": tangent,
            "torch.func.jvp(Cube.apply, ...)": func_jvp,
            "vmap(grad(Cube.apply)) with generate_vmap_rule": torch.func.vmap(
                torch.func.grad(Cube.apply)
            )(x),
            "vmap(CubeManualVmap.apply)(3x2 batch)": torch.func.vmap(CubeManualVmap.apply)(batch),
            "gradcheck(Cube, check_forward_ad=True)": gradcheck(
                Cube.apply, (x.clone().requires_grad_(),), check_forward_ad=True
            ),
        }
    results["what the vmap staticmethod was told"] = seen["vmap info"]
    return results


if __name__ == "__main__":
    from pprint import pprint

    pprint(transforms_support())
