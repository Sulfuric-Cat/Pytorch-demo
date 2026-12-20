"""python_native: operators written in kernel DSLs

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs torch.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch


def python_native_backend() -> dict[str, Any]:
    """Query and switch the operators that PyTorch implements in Python kernel DSLs.

    Some operators (scaled matmul, attention variants) ship as Triton or CuTe DSL
    kernels instead of C++. This backend lists them and lets you fall back to the
    stock implementation, per operator, per DSL or per dispatch key. The DSLs need
    a GPU, so on a CPU machine every one of them reports unavailable.
    """
    native = torch.backends.python_native
    dsls = []
    for name in native.all_dsls:
        controller = getattr(native, name)
        dsls.append(
            {
                "dsl": controller.name,
                "available": controller.available,
                "enabled": controller.enabled,
                "version": str(controller.version),
                "operators": ", ".join(native.get_dsl_operations(name)) or "(none registered)",
            }
        )

    # operations_disabled is the scoped form of disable_operations /
    # enable_operations: the operator is routed back to the stock kernel inside
    # the block. It works whether or not a DSL kernel is registered for it.
    with native.operations_disabled("scaled_mm"):
        inside = native.is_operation_disabled("scaled_mm")
    native.disable_operations("scaled_mm")
    after_disable = native.is_operation_disabled("scaled_mm")
    native.enable_operations("scaled_mm")

    first = getattr(native, native.all_dsls[0])
    # A whole DSL can be switched off the same way, e.g. to rule Triton out
    # while hunting a wrong result.
    with first.disabled():
        dsl_inside = native.is_dsl_disabled(first.name)

    with warnings.catch_warnings():
        # Re-enabling a key registers its kernels again, which the dispatcher
        # reports once as "overriding a previously registered kernel".
        warnings.simplefilter("ignore")
        native.disable_dispatch_keys("CUDA")
        native.enable_dispatch_keys("CUDA")
    return {
        "all_dsls": list(native.all_dsls),
        "available_dsls": list(native.available_dsls),
        "dsls": dsls,
        "inside operations_disabled('scaled_mm')": inside,
        "after disable_operations('scaled_mm')": after_disable,
        "after enable_operations('scaled_mm')": native.is_operation_disabled("scaled_mm"),
        f"inside {first.name}.disabled()": dsl_inside,
        f"{first.name} disabled afterwards": native.is_dsl_disabled(first.name),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(python_native_backend())
