"""opacus/03 · Privacy accounting and schedulers.

The noise in DP-SGD only means something once an accountant turns it into
a guarantee. Every step at sampling rate q with noise multiplier sigma
spends some privacy; an accountant composes those steps into one
(epsilon, delta). Opacus has three, which differ in tightness and speed:
RDP (Renyi DP, a safe upper bound), PRV (privacy random variables, a
numerically tight estimate with an error bound) and GDP (Gaussian DP, a
central-limit approximation). This topic draws all three for the same run,
inverts them to find the noise for a target epsilon, and shows how noise
and clipping schedules change over training.

Docs: https://opacus.ai/api/accounting/accounting.html
      https://opacus.ai/api/accounting/rdp.html
      https://opacus.ai/api/accounting/utils.html
      https://opacus.ai/api/noise_scheduler.html
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch

from torch_tour.ecosystem.opacus.t01_privacy_engine import doc, mlp, one_thread, quiet
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

opacus = optional_import("opacus")
accountants = optional_import("opacus.accountants")
accountant_utils = optional_import("opacus.accountants.utils")
optimizers = optional_import("opacus.optimizers")
schedulers = optional_import("opacus.schedulers")

_IA = "opacus.accountants.accountant.IAccountant"
_SCHED = doc("noise_scheduler.html")

TOPIC = Topic(
    id="opacus/03",
    title="Privacy accounting and schedulers",
    summary=(
        "RDPAccountant, GaussianAccountant and PRVAccountant on the same run (epsilon versus "
        "steps), the IAccountant interface and create_accountant, get_noise_multiplier for a "
        "target epsilon, the numbers the retired compute_dp_sgd_privacy script printed, and "
        "the noise and gradient-clipping schedulers."
    ),
    requires=("lib:opacus",),
    apis=(
        Api("opacus.accountants.IAccountant", url=doc("accounting/iaccountant.html", _IA)),
        Api(
            "opacus.accountants.IAccountant.step",
            url=doc("accounting/iaccountant.html", f"{_IA}.step"),
        ),
        Api(
            "opacus.accountants.IAccountant.get_epsilon",
            url=doc("accounting/iaccountant.html", f"{_IA}.get_epsilon"),
        ),
        Api(
            "opacus.accountants.IAccountant.mechanism",
            url=doc("accounting/iaccountant.html", f"{_IA}.mechanism"),
        ),
        Api(
            "opacus.accountants.IAccountant.state_dict",
            url=doc("accounting/iaccountant.html", f"{_IA}.state_dict"),
        ),
        Api(
            "opacus.accountants.IAccountant.load_state_dict",
            url=doc("accounting/iaccountant.html", f"{_IA}.load_state_dict"),
        ),
        Api(
            "opacus.accountants.IAccountant.get_optimizer_hook_fn",
            url=doc("accounting/iaccountant.html", f"{_IA}.get_optimizer_hook_fn"),
        ),
        Api(
            "opacus.accountants.RDPAccountant",
            url=doc("accounting/rdp.html", "opacus.accountants.rdp.RDPAccountant"),
        ),
        Api("opacus.accountants.RDPAccountant.get_privacy_spent", url=doc("accounting/rdp.html")),
        Api(
            "opacus.accountants.GaussianAccountant",
            url=doc("accounting/gdp.html", "opacus.accountants.gdp.GaussianAccountant"),
        ),
        Api("opacus.accountants.PRVAccountant", url=doc("accounting/accounting.html")),
        Api("opacus.accountants.create_accountant", url=doc("accounting/accounting.html")),
        Api(
            "opacus.accountants.utils.get_noise_multiplier",
            url=doc("accounting/utils.html", "opacus.accountants.utils.get_noise_multiplier"),
        ),
        Api("opacus.optimizers.DPOptimizer.attach_step_hook", url=doc("optim/dp_optimizer.html")),
        Api("opacus.schedulers.ExponentialNoise", url=_SCHED),
        Api("opacus.schedulers.LambdaNoise", url=_SCHED),
        Api("opacus.schedulers.StepNoise", url=_SCHED),
        Api("opacus.schedulers.ExponentialGradClip", url=_SCHED),
        Api("opacus.schedulers.LambdaGradClip", url=_SCHED),
        Api("opacus.schedulers.StepGradClip", url=_SCHED),
    ),
    docs=(
        "https://opacus.ai/api/accounting/accounting.html",
        "https://opacus.ai/api/noise_scheduler.html",
        "https://arxiv.org/abs/1702.07476",
        "https://arxiv.org/abs/2106.02848",
        "https://arxiv.org/abs/1905.02383",
    ),
)

MECHANISMS = ("rdp", "gdp", "prv")


@demo("Three accountants, one training run", slow=True, fast={"points": 3, "steps": 300})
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


@demo("get_noise_multiplier: the noise for a target epsilon", slow=True, fast={"epochs": 2})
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


@demo("What compute_dp_sgd_privacy printed, computed with the accountant")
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


@demo("Accountant state and the optimizer hook")
def accountant_state(steps: int = 30, seed: int = 0) -> dict[str, Any]:
    """An accountant is plain state: its history list.

    PrivacyEngine connects it to the optimizer with
    `optimizer.attach_step_hook(accountant.get_optimizer_hook_fn(...))`: after
    every real optimizer step the hook records (noise_multiplier,
    sample_rate). Doing the same by hand shows there is no magic; the state
    dict is what a checkpoint stores.
    """
    model = mlp(seed)
    optimizer = optimizers.DPOptimizer(
        torch.optim.SGD(model.parameters(), lr=0.1),
        noise_multiplier=1.3,
        max_grad_norm=1.0,
        expected_batch_size=32,
    )
    accountant = accountants.RDPAccountant()
    optimizer.attach_step_hook(accountant.get_optimizer_hook_fn(sample_rate=32 / 1000))
    # GradSampleModule hooks the same parameter objects the optimizer holds.
    wrapped = opacus.GradSampleModule(model)
    g = torch.Generator().manual_seed(seed)
    with one_thread(), quiet():
        for _ in range(steps):
            x = torch.randn(32, 2, generator=g)
            y = torch.randint(0, 2, (32,), generator=g)
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(wrapped(x), y).backward()
            optimizer.step()
        state = accountant.state_dict()
        restored = accountants.RDPAccountant()
        restored.load_state_dict(state)
        same = restored.get_epsilon(1e-5) == accountant.get_epsilon(1e-5)
    return {
        "history after the steps": accountant.history,
        "state_dict": dict(state),
        "restored accountant gives the same epsilon": same,
        "epsilon": float(accountant.get_epsilon(1e-5)),
    }


def _dp_optimizer(noise: float, clip: float) -> Any:
    return optimizers.DPOptimizer(
        torch.optim.SGD(mlp().parameters(), lr=0.1),
        noise_multiplier=noise,
        max_grad_norm=clip,
        expected_batch_size=32,
    )


@demo("Noise and clipping schedules", slow=True, fast={"epochs": 4})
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
