"""get_noise_multiplier: the noise for a target epsilon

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
import opacus.accountants.utils as accountant_utils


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


def noise_for_target(
    target_epsilon: float = 2.0,
    sample_rate: float = 0.01,
    epochs: int = 10,
    delta: float = 1e-5,
) -> dict[str, Any]:
    """Invert the accountant: which sigma spends exactly the budget?

    get_noise_multiplier bisects over sigma until the accountant's epsilon
    for the planned run is within `epsilon_tolerance` of the target. A
    tighter accountant needs less noise for the same guarantee, which is the
    practical reason to prefer PRV over RDP. (One epoch at sample rate q is
    1/q steps.)
    """
    steps = int(epochs / sample_rate)
    rows = []
    with quiet():
        for mechanism in ("rdp", "prv"):
            start = time.perf_counter()
            sigma = accountant_utils.get_noise_multiplier(
                target_epsilon=target_epsilon,
                target_delta=delta,
                sample_rate=sample_rate,
                epochs=epochs,
                accountant=mechanism,
            )
            # Check: replay the run in a fresh accountant.
            check = accountants.create_accountant(mechanism)
            check.history = [(sigma, sample_rate, steps)]
            rows.append(
                {
                    "accountant": mechanism,
                    "noise multiplier": sigma,
                    "epsilon of the planned run": float(check.get_epsilon(delta)),
                    "seconds": time.perf_counter() - start,
                }
            )
    return {"rows": rows, "steps": steps}


if __name__ == "__main__":
    from pprint import pprint

    pprint(noise_for_target())
