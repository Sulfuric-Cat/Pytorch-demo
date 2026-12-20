"""What compute_dp_sgd_privacy printed, computed with the accountant

From torch-tour opacus/03, Privacy accounting and schedulers. Runs on its own; needs opacus.

Generated from src/torch_tour/ecosystem/opacus/t03_accounting.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import math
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


def dp_sgd_privacy(
    dataset_size: int = 60000,
    batch_size: int = 256,
    noise_multiplier: float = 1.1,
    epochs: int = 60,
    delta: float = 1e-5,
) -> dict[str, Any]:
    """The classic "MNIST with DP-SGD" numbers, without the script.

    Opacus 1.6.0 no longer ships `opacus.scripts.compute_dp_sgd_privacy`.
    The script converted the training setup to a sample rate and a number of
    steps, ran the RDP accountant and reported epsilon together with the
    Renyi order alpha at which the bound is tightest. get_privacy_spent
    returns exactly that pair.
    """
    # The script's conversion: q = B / N, and epochs x N / B steps (rounded up).
    sample_rate = batch_size / dataset_size
    steps = math.ceil(epochs * dataset_size / batch_size)
    rdp = accountants.RDPAccountant()
    rdp.history = [(noise_multiplier, sample_rate, steps)]
    with quiet():
        epsilon, alpha = rdp.get_privacy_spent(delta=delta)
        prv = accountants.PRVAccountant()
        prv.history = list(rdp.history)
        tight = prv.get_epsilon(delta)
    return {
        "sample rate": sample_rate,
        "steps": steps,
        "epsilon (RDP)": float(epsilon),
        "optimal Renyi order alpha": float(alpha),
        "epsilon (PRV), for comparison": float(tight),
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(dp_sgd_privacy())
