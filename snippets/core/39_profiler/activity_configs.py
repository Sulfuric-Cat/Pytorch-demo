"""Activity configuration objects (hardware counters, Cuspy)

From torch-tour core/39, Profiler. Runs on its own; needs torch.

Generated from src/torch_tour/core/t39_profiler.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import torch
from torch.profiler import ProfilerAction, ProfilerActivity


def activity_configs() -> dict[str, str]:
    """The objects that select fine-grained activity types and GPU hardware counters.

    They only take effect with a CUDA or XPU build, so here they are constructed
    and shown, not passed to a profile.
    """
    # Hardware counters are sampled by the GPU driver; the metric names are
    # backend-specific strings, this one is an NVIDIA CUPTI metric.
    counters = torch.profiler.PerformanceMetricsConfig(
        metric_names=["sm__throughput.avg.pct_of_peak_sustained_elapsed"], sampling_interval_ms=1.0
    )
    # Cuspy is the newer CUDA collector; it can also record CUDA-graph dependencies.
    cuspy = torch.profiler.CuspyConfig(enable_graph_dependencies=True)
    config = torch.profiler.ProfilerActivityConfig(profiler_configs=[counters])
    return {
        "PerformanceMetricsConfig": repr(counters),
        "CuspyConfig": repr(cuspy),
        "ProfilerActivityConfig": repr(config),
        "how it is passed": "profile(activities=[CPU, {ProfilerActivity.CUDA: config}])",
        "ProfilerActivity members": ", ".join(ProfilerActivity.__members__),
        # DEVICE_STOPPED is set by the profiler itself; a schedule must not return it.
        "ProfilerAction members": ", ".join(a.name for a in ProfilerAction),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(activity_configs())
