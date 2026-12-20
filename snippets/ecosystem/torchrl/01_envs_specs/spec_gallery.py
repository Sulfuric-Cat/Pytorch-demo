"""Every TensorSpec class

From torch-tour torchrl/01, Specs and environments. Runs on its own; needs torch, torchrl.

Generated from src/torch_tour/ecosystem/torchrl/t01_envs_specs.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
import torchrl.data as rl_data


def _short(value: Any, limit: int = 60) -> str:
    text = str(value.tolist()) if isinstance(value, torch.Tensor) else str(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def spec_gallery(seed: int = 0) -> list[dict[str, Any]]:
    """One instance of every spec class: what it holds, a random sample and its checks.

    A spec is what an env promises about one entry. Collectors use `rand` for
    random exploration, losses read `shape` and `dtype` to size networks, and
    `is_in` / `project` keep actions legal.
    """
    d = rl_data
    specs = {
        "Bounded": d.Bounded(low=-2.0, high=2.0, shape=(3,)),
        "Bounded (int)": d.Bounded(low=0, high=9, shape=(3,), dtype=torch.int64),
        "Unbounded": d.Unbounded(shape=(3,)),
        "Categorical": d.Categorical(n=4),
        "OneHot": d.OneHot(n=4),
        "Binary": d.Binary(n=4),
        "MultiCategorical": d.MultiCategorical(nvec=[2, 3, 4]),
        "MultiOneHot": d.MultiOneHot(nvec=[2, 3]),
        "Composite": d.Composite(pos=d.Bounded(-1.0, 1.0, shape=(2,)), cell=d.Categorical(9)),
        "NonTensor": d.NonTensor(shape=(), example_data="any python object"),
    }
    rows = []
    # spec.rand() takes no generator argument, so the global seed is the only
    # handle on its randomness; fork_rng restores the global state afterwards.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for name, spec in specs.items():
            sample = spec.rand()
            if isinstance(spec, d.Composite):
                shown = {k: _short(v) for k, v in sample.items()}
            elif isinstance(spec, d.NonTensor):
                shown = sample.data
            else:
                shown = sample
            rows.append(
                {
                    "spec": name,
                    # Bounded and Unbounded construct a subclass that records
                    # whether the domain is continuous or discrete.
                    "class": type(spec).__name__,
                    "shape": str(tuple(spec.shape)),
                    "dtype": str(getattr(spec, "dtype", None)).replace("torch.", ""),
                    "domain": getattr(spec, "domain", "-"),
                    "rand()": _short(shown),
                    "is_in(rand())": bool(spec.is_in(sample)),
                    "zero()": _short(spec.zero()) if name != "NonTensor" else "-",
                }
            )
    return rows


if __name__ == "__main__":
    from pprint import pprint

    pprint(spec_gallery())
