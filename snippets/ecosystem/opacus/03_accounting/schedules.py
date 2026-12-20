"""Noise and clipping schedules

From torch-tour opacus/03, Privacy accounting and schedulers. Runs on its own; needs opacus, torch.

Generated from src/torch_tour/ecosystem/opacus/t03_accounting.py by tools/snippets.py. Edit that file, not this one.
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Iterator
from typing import Any

import opacus.accountants as accountants
import opacus.optimizers as optimizers
import opacus.schedulers as schedulers
import torch
from torch import nn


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


def mlp(seed: int = 0, hidden: int = 32) -> nn.Sequential:
    """2 -> hidden -> hidden -> 2 with tanh.

    Tanh instead of ReLU is a common choice for DP-SGD: clipped, noisy
    updates push ReLU units into the dead zone more easily.
    """
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(2, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2)
    )


def _dp_optimizer(noise: float, clip: float) -> Any:
    return optimizers.DPOptimizer(
        torch.optim.SGD(mlp().parameters(), lr=0.1),
        noise_multiplier=noise,
        max_grad_norm=clip,
        expected_batch_size=32,
    )


def schedules(
    epochs: int = 20,
    gamma: float = 0.9,
    step_size: int = 5,
    sample_rate: float = 0.02,
    delta: float = 1e-5,
) -> dict[str, Any]:
    """Each scheduler changes the optimizer's noise_multiplier or max_grad_norm per epoch.

    Call `scheduler.step()` once per epoch, like an LR scheduler. Exponential
    multiplies by gamma every epoch, Step every `step_size` epochs, Lambda
    multiplies the *initial* value by a function of the epoch. Less noise
    later in training means more privacy spent per step, so the accountant
    must see the actual noise of every step: the epsilon column replays the
    noise schedule through an RDP accountant.
    """
    # With Poisson sampling at rate q, one epoch is 1/q steps on average.
    steps_per_epoch = int(1 / sample_rate)
    noise_makers = {
        "constant": None,
        "ExponentialNoise": lambda o: schedulers.ExponentialNoise(o, gamma=gamma),
        "StepNoise": lambda o: schedulers.StepNoise(o, step_size=step_size, gamma=gamma),
        "LambdaNoise": lambda o: schedulers.LambdaNoise(
            o, noise_lambda=lambda epoch: 1.0 / (1 + 0.05 * epoch)
        ),
    }
    clip_makers = {
        "ExponentialGradClip": lambda o: schedulers.ExponentialGradClip(o, gamma=gamma),
        "StepGradClip": lambda o: schedulers.StepGradClip(o, step_size=step_size, gamma=gamma),
        "LambdaGradClip": lambda o: schedulers.LambdaGradClip(
            o, scheduler_function=lambda epoch: 1.0 + 0.1 * epoch
        ),
    }
    noise: dict[str, list[float]] = {}
    epsilon: dict[str, list[float]] = {}
    with quiet():
        for name, make in noise_makers.items():
            optimizer = _dp_optimizer(1.5, 1.0)
            scheduler = make(optimizer) if make else None
            accountant = accountants.RDPAccountant()
            noise[name], epsilon[name] = [], []
            for _ in range(epochs):
                noise[name].append(float(optimizer.noise_multiplier))
                for _ in range(steps_per_epoch):
                    accountant.step(
                        noise_multiplier=optimizer.noise_multiplier, sample_rate=sample_rate
                    )
                epsilon[name].append(float(accountant.get_epsilon(delta)))
                if scheduler is not None:
                    scheduler.step()
        clip: dict[str, list[float]] = {}
        for name, make in clip_makers.items():
            optimizer = _dp_optimizer(1.5, 1.0)
            scheduler = make(optimizer)
            clip[name] = []
            for _ in range(epochs):
                clip[name].append(float(optimizer.max_grad_norm))
                scheduler.step()
    return {
        "epochs": list(range(epochs)),
        "noise multiplier": noise,
        "epsilon": epsilon,
        "max grad norm": clip,
    }


if __name__ == "__main__":
    from pprint import pprint

    pprint(schedules())
