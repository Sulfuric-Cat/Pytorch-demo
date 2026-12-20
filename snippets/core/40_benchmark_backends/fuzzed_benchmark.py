"""Fuzzer: benchmark over random shapes

From torch-tour core/40, Benchmarking, threads and backends. Runs on its own; needs torch.

Generated from src/torch_tour/core/t40_benchmark_backends.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

from torch.utils.benchmark import FuzzedParameter, FuzzedTensor, Fuzzer, Timer


def _us(seconds: float) -> float:
    return round(seconds * 1e6, 3)


def fuzzed_benchmark(samples: int = 12, seed: int = 0, max_elements: int = 65536) -> dict[str, Any]:
    """Time an operator on randomly drawn tensor shapes and layouts.

    A benchmark on one hand-picked shape says little about the other shapes. The
    Fuzzer draws sizes, dimension order and step sizes from distributions, so
    slow corners (here: non-contiguous inputs) show up without being planned.
    """
    fuzzer = Fuzzer(
        parameters=[
            # loguniform spreads the samples evenly over orders of magnitude.
            FuzzedParameter("rows", minval=4, maxval=1024, distribution="loguniform"),
            FuzzedParameter("cols", minval=4, maxval=1024, distribution="loguniform"),
        ],
        tensors=[
            FuzzedTensor(
                "x",
                size=("rows", "cols"),
                # Half of the tensors get permuted dimensions or strides, which
                # is what views and transposes produce in real code.
                probability_contiguous=0.5,
                min_elements=64,
                max_elements=max_elements,
            )
        ],
        # A seed makes the "random" benchmark repeatable.
        seed=seed,
    )
    rows = []
    for tensors, tensor_params, params in fuzzer.take(samples):
        x = tensors["x"]
        measured = Timer("x.exp()", globals={"x": x}).blocked_autorange(min_run_time=0.01)
        rows.append(
            {
                "shape": tuple(x.shape),
                "elements": tensor_params["x"]["numel"],
                "contiguous": tensor_params["x"]["is_contiguous"],
                "median us": _us(measured.median),
                "ns per element": round(measured.median * 1e9 / x.numel(), 3),
                "params": f"rows={params['rows']}, cols={params['cols']}",
            }
        )
    return {
        "rows": rows,
        # A dict of {choice: probability} is documented as a third kind of
        # distribution. In torch 2.15.0 its validation is inverted: a dict that
        # sums to 1 is rejected as "not normalized", so only the two named
        # distributions are used here.
        "dict distributions": _dict_distribution_status(),
    }


def _dict_distribution_status() -> str:
    try:
        FuzzedParameter("k", distribution={1: 0.5, 2: 0.5})
    except AssertionError as err:
        return f"rejected in this version: AssertionError: {err}"
    return "accepted"


if __name__ == "__main__":
    from pprint import pprint

    pprint(fuzzed_benchmark())
