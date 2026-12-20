"""AveragedModel: SWA and EMA on numbers you can check

From torch-tour core/27, LR schedulers and weight averaging. Runs on its own; needs torch.

Generated from src/torch_tour/core/t27_schedulers.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.optim import swa_utils


def averaging_functions(decay: float = 0.9) -> dict[str, Any]:
    """Feed a 'model' with one weight the values 1, 2, 3, 4 and watch each average.

    SWA is the plain running mean of the weights it was shown; EMA forgets old
    weights exponentially. `avg_fn` computes one parameter at a time,
    `multi_avg_fn` updates all parameters in place in one call (faster for
    large models). The four `get_*` helpers return ready-made functions of both
    kinds.
    """
    model = nn.Linear(1, 1, bias=False)
    u = swa_utils
    averages = {
        "SWA (default)": u.AveragedModel(model),
        "SWA, get_swa_avg_fn()": u.AveragedModel(model, avg_fn=u.get_swa_avg_fn()),
        "SWA, get_swa_multi_avg_fn()": u.AveragedModel(
            model, multi_avg_fn=u.get_swa_multi_avg_fn()
        ),
        "EMA, get_ema_avg_fn(decay)": u.AveragedModel(model, avg_fn=u.get_ema_avg_fn(decay)),
        "EMA, get_ema_multi_avg_fn(decay)": u.AveragedModel(
            model, multi_avg_fn=u.get_ema_multi_avg_fn(decay)
        ),
        # Any rule you like: (current average, new weights, number averaged so far).
        "custom avg_fn: maximum so far": u.AveragedModel(
            model, avg_fn=lambda average, new, count: torch.maximum(average, new)
        ),
    }
    values = [1.0, 2.0, 3.0, 4.0]
    history: dict[str, list[float]] = {name: [] for name in averages}
    for value in values:
        with torch.no_grad():
            model.weight.fill_(value)
        for name, average in averages.items():
            # The first call copies the weights; later calls apply the rule.
            average.update_parameters(model)
            history[name].append(float(average.module.weight.detach()))

    ema_expected, ema = [], 0.0
    for i, value in enumerate(values):
        ema = value if i == 0 else decay * ema + (1 - decay) * value
        ema_expected.append(ema)
    swa = averages["SWA (default)"]
    return {
        "weights shown": values,
        "history": history,
        "expected SWA (running mean)": [sum(values[: i + 1]) / (i + 1) for i in range(4)],
        "expected EMA": ema_expected,
        "n_averaged": int(swa.n_averaged),
        # The wrapped copy lives in .module, and calling the wrapper calls it.
        "averaged model output for x=1": float(swa(torch.ones(1, 1)).detach()),
        "n_averaged is a buffer, saved with state_dict": "n_averaged" in swa.state_dict(),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(averaging_functions())
