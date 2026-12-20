"""The low-level Library API

From torch-tour core/38, Custom operators and `__torch_function__`. Runs on its own; needs torch.

Generated from src/torch_tour/core/t38_custom_ops.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import gc
import io
import itertools
import os
import warnings
from typing import Any

import torch
from torch import Tensor
from torch.library import Library, fallthrough_kernel

# Operators live in one process-wide registry and cannot be redefined. Every
# demo run therefore uses a fresh namespace, so running a notebook cell twice
# defines new operators instead of failing with "already registered".
_RUN = itertools.count()


def _namespace(tag: str) -> str:
    return f"tour_{tag}_{os.getpid()}_{next(_RUN)}"


@contextlib.contextmanager
def _quiet() -> Any:
    """Silence warnings and printed output; tracing failures print whole graphs."""
    sink = io.StringIO()
    with (
        contextlib.redirect_stdout(sink),
        contextlib.redirect_stderr(sink),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        yield sink


def low_level_library() -> dict[str, Any]:
    """Define an operator by schema, give it kernels per dispatch key, override and restore."""
    ns = _namespace("lib")
    # "DEF" creates a namespace this object owns. Deleting the Library object
    # removes everything registered through it: the cleanup custom_op lacks.
    lib = Library(ns, "DEF")
    name = lib.define("clamp_pos(Tensor x, float limit) -> Tensor")
    lib.impl("clamp_pos", lambda x, limit: x.clamp(0, limit), "CPU")
    # A Meta kernel computes shapes only; it is what tracing with fake tensors uses.
    lib.impl("clamp_pos", lambda x, limit: torch.empty_like(x), "Meta")
    op = getattr(torch.ops, ns).clamp_pos.default
    values = torch.tensor([-1.0, 0.5, 3.0])
    out = op(values, 1.0).tolist()
    meta = op(torch.empty(7, device="meta"), 1.0)

    # The same, through the function forms with a qualified name.
    torch.library.define(f"{ns}::twice", "(Tensor x) -> Tensor", lib=lib)
    # "default" means "for every device", fine for code made of torch operations.
    torch.library.impl(f"{ns}::twice", "default", lambda x: x * 2, lib=lib)
    twice = getattr(torch.ops, ns).twice(torch.ones(2)).tolist()

    # An operator without an autograd kernel warns when backward reaches it.
    # For a non-differentiable operator, a fallthrough on the Autograd key
    # says "nothing to do here, go to the next key" and removes the warning.
    lib.define("sign_a(Tensor x) -> Tensor")
    lib.define("sign_b(Tensor x) -> Tensor")
    lib.impl("sign_a", lambda x: x.sign(), "CPU")
    lib.impl("sign_b", lambda x: x.sign(), "CPU")
    lib.impl("sign_b", fallthrough_kernel, "Autograd")
    warned = {}
    for label in ("sign_a", "sign_b"):
        x = torch.tensor([-2.0, 3.0], requires_grad=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            getattr(getattr(torch.ops, ns), label)(x).sum().backward()
        warned[label] = [str(w.message).split(": ", 1)[-1][:70] for w in caught] or "none"

    # Override the CPU kernel from a second Library of kind "IMPL", calling the
    # original kernel from inside. with_keyset=True passes the dispatch key set
    # that call_boxed needs.
    original = torch.library.get_kernel(op, "CPU")
    override = Library(ns, "IMPL")

    def times_ten(keyset: Any, x: Tensor, limit: float) -> Tensor:
        return original.call_boxed(keyset, x, limit) * 10

    with _quiet():
        override.impl("clamp_pos", times_ten, "CPU", with_keyset=True)
    overridden = op(values, 1.0).tolist()
    del override
    gc.collect()
    restored = op(values, 1.0).tolist()

    # Metadata for torch.compile: which arguments must live in symmetric
    # (peer-to-peer) memory. It needs a group_name argument; nothing runs here.
    lib.define("all_reduce_sketch(Tensor input, str group_name) -> Tensor")
    lib.register_symm_mem_args("all_reduce_sketch", ["input"])

    del lib
    gc.collect()
    return {
        "define returned": name,
        "schema": str(op._schema),
        "CPU kernel": out,
        "Meta kernel: output": f"{meta.device}, shape {tuple(meta.shape)}",
        "torch.library.define + impl('default')": twice,
        "backward warnings without / with fallthrough": warned,
        "override calling the original kernel": overridden,
        "after deleting the override": restored,
        "operator still exists after del lib": hasattr(getattr(torch.ops, ns), "twice"),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(low_level_library())
