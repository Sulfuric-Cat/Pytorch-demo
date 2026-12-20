"""Three accountants, one training run

From torch-tour opacus/03, Privacy accounting and schedulers. Runs on its own; needs opacus.

Generated from src/torch_tour/ecosystem/opacus/t03_accounting.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import time
import warnings
from collections.abc import Iterator
from typing import Any

import opacus.accountants as accountants


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """Silence Opacus's UserWarnings inside the block.

    Opacus warns that secure_mode is off (the default random generator is
    not cryptographically secure, fine for study but not for deployment) and
    about other informational matters on every make_private call.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


MECHANISMS = ("rdp", "gdp", "prv")


def epsilon_vs_steps(
    noise_multiplier: float = 1.0,
    sample_rate: float = 0.01,
    steps: int = 2000,
    points: int = 10,
    delta: float = 1e-5,
) -> dict[str, Any]:
    """Epsilon after each block of steps, from each accountant.

    All three implement IAccountant: `step(noise_multiplier, sample_rate)`
    records one step (consecutive identical steps are stored as one history
    entry with a count), `get_epsilon(delta)` composes the history.
    `create_accountant` builds one from its mechanism name, the string
    PrivacyEngine(accountant=...) takes. RDP gives the largest epsilon (a
    valid but loose bound); PRV is tighter; GDP's central-limit
    approximation gives the smallest number, which is an estimate rather
    than a guarantee.
    """
    block = steps // points
    curves: dict[str, list[float]] = {}
    rows = []
    for mechanism in MECHANISMS:
        # GDP warns on creation that it "can underestimate privacy expenditure".
        with quiet():
            accountant = accountants.create_accountant(mechanism)
        start = time.perf_counter()
        values = []
        with quiet():
            for _ in range(points):
                for _ in range(block):
                    accountant.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate)
                values.append(float(accountant.get_epsilon(delta)))
        curves[type(accountant).__name__] = values
        if isinstance(accountant, accountants.GaussianAccountant):
            # GDP's history is the same; only the composition differs.
            assert accountant.mechanism() == "gdp"
        rows.append(
            {
                "accountant": type(accountant).__name__,
                "mechanism()": accountant.mechanism(),
                "is an IAccountant": isinstance(accountant, accountants.IAccountant),
                "history": accountant.history,
                "final epsilon": values[-1],
                "seconds": time.perf_counter() - start,
            }
        )
    return {"steps": [block * (i + 1) for i in range(points)], "epsilon": curves, "rows": rows}


if __name__ == "__main__":
    from pprint import pprint

    pprint(epsilon_vs_steps())
