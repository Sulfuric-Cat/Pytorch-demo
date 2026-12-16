"""captum/05 · Metrics and robustness.

Attribution maps look convincing whether or not they are right, so Captum
offers two numbers to check them: infidelity (do the attributions predict
how the output changes when the input is perturbed?) and sensitivity (does
the explanation itself jump when the input barely moves?). The robustness
module turns the question around and attacks the model: FGSM and PGD find
small perturbations that flip a prediction, MinParamPerturbation finds the
smallest setting of any perturbation that does, and AttackComparator runs
a set of attacks and reports a metric for each.

Docs: https://captum.ai/api/metrics.html
      https://captum.ai/api/robust.html
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from torch_tour.ecosystem.captum.t01_gradient_attribution import (
    CLASSES,
    one_thread,
    pick,
    quiet,
    train_shapes,
)
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

attr = optional_import("captum.attr")
metrics = optional_import("captum.metrics")
robust = optional_import("captum.robust")

TOPIC = Topic(
    id="captum/05",
    title="Metrics and robustness",
    summary=(
        "Infidelity and max-sensitivity of six attribution methods on one image, accuracy "
        "under FGSM and PGD attacks as the budget grows, the smallest noise level that flips "
        "a prediction (MinParamPerturbation), and AttackComparator summarising several "
        "attacks at once."
    ),
    requires=("lib:captum",),
    apis=(
        Api("captum.metrics.infidelity"),
        Api("captum.metrics.sensitivity_max"),
        Api("captum.robust.FGSM"),
        Api("captum.robust.FGSM.perturb"),
        Api("captum.robust.PGD"),
        Api("captum.robust.PGD.perturb"),
        Api("captum.robust.MinParamPerturbation"),
        Api("captum.robust.MinParamPerturbation.evaluate"),
        Api("captum.robust.AttackComparator"),
        Api("captum.robust.AttackComparator.add_attack"),
        Api("captum.robust.AttackComparator.evaluate"),
        Api("captum.robust.AttackComparator.summary"),
        Api("captum.robust.AttackComparator.reset"),
    ),
    docs=(
        "https://captum.ai/api/metrics.html",
        "https://captum.ai/api/robust.html",
        "https://arxiv.org/abs/1901.09392",
        "https://arxiv.org/abs/1706.06083",
    ),
)


def _methods(model: torch.nn.Module) -> dict[str, Callable[..., torch.Tensor]]:
    """Explanation functions: (inputs, target) -> attributions of the inputs' shape."""
    saliency = attr.Saliency(model)
    tunnel = attr.NoiseTunnel(saliency)
    return {
        "Saliency": lambda x, target: saliency.attribute(x, target=target, abs=False),
        "InputXGradient": attr.InputXGradient(model).attribute,
        "IntegratedGradients": lambda x, target: attr.IntegratedGradients(model).attribute(
            x, target=target, n_steps=16
        ),
        "DeepLift": attr.DeepLift(model).attribute,
        "GuidedBackprop": attr.GuidedBackprop(model).attribute,
        "SmoothGrad": lambda x, target: tunnel.attribute(
            x, nt_type="smoothgrad", nt_samples=8, stdevs=0.1, target=target, abs=False
        ),
    }


@demo("Infidelity and sensitivity of six attribution methods")
def infidelity_sensitivity(
    index: int = 0, noise: float = 0.1, radius: float = 0.05, n_perturb: int = 16, seed: int = 0
) -> dict[str, Any]:
    """Score each explanation: lower is better for both numbers.

    infidelity perturbs the input with random noise I and compares the
    predicted change (attributions dotted with I) with the actual change of
    the output, as a mean squared error. With `normalize=True` Captum first
    rescales the attributions by the best-fitting constant, so a method is
    not punished for a mere scale. sensitivity_max re-runs the explanation
    on inputs moved by at most `radius` and reports the largest relative
    change of the attribution.
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]
    image, cls, facts = pick(trained, index)
    g = torch.Generator().manual_seed(seed)

    def perturb(inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # infidelity wants (perturbation, perturbed input); the perturbation
        # is what was *removed*, so it is input minus perturbed input.
        noise_ = noise * torch.randn(inputs.shape, generator=g)
        return noise_, inputs - noise_

    rows = []
    with quiet(), one_thread():
        for name, explain in _methods(model).items():
            # Some of the methods sample noise from the global generator.
            torch.manual_seed(seed)
            attributions = explain(image.clone().requires_grad_(), target=cls).detach()
            infid = metrics.infidelity(
                model,
                perturb,
                image,
                attributions,
                target=cls,
                n_perturb_samples=n_perturb,
                normalize=True,
            )
            sens = metrics.sensitivity_max(
                explain,
                image.clone().requires_grad_(),
                perturb_radius=radius,
                n_perturb_samples=n_perturb // 2,
                target=cls,
            )
            rows.append(
                {"method": name, "infidelity": float(infid), "sensitivity_max": float(sens)}
            )
    return {"rows": rows, **facts}


@demo("Accuracy under FGSM and PGD attacks", slow=True, fast={"epsilons": (0.0, 0.2)})
def attack_accuracy(
    epsilons: tuple[float, ...] = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3),
    pgd_steps: int = 10,
    show_epsilon: float = 0.15,
    seed: int = 0,
) -> dict[str, Any]:
    """Validation accuracy when every image may change by at most epsilon per pixel.

    FGSM takes one step of size epsilon along the sign of the loss gradient.
    PGD takes several smaller steps and projects back into the epsilon box
    after each, which usually makes it the stronger attack. On this small
    network that holds at small budgets; at larger ones FGSM's single
    full-size step flips more images than PGD's small steps (which return
    the last iterate, not the best). Any attack only gives an upper bound on
    robust accuracy. `lower_bound`/`upper_bound` keep pixels in [0, 1].
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]
    x, y = trained["x_val"], trained["y_val"]
    fgsm = robust.FGSM(model, lower_bound=0.0, upper_bound=1.0)
    pgd = robust.PGD(model, lower_bound=0.0, upper_bound=1.0)
    curves: dict[str, list[float]] = {"FGSM": [], "PGD": []}
    examples: dict[str, torch.Tensor] = {}
    with quiet(), one_thread():
        for eps in epsilons:
            adv_fgsm = fgsm.perturb(x, epsilon=eps, target=y)
            # PGD's step size of a quarter of the radius lets it cross the box
            # in four steps and still refine with the rest.
            adv_pgd = pgd.perturb(
                x, radius=eps, step_size=max(eps / 4, 1e-6), step_num=pgd_steps, target=y
            )
            with torch.no_grad():
                for name, adv in (("FGSM", adv_fgsm), ("PGD", adv_pgd)):
                    curves[name].append(float((model(adv).argmax(1) == y).float().mean()))
        adv_fgsm = fgsm.perturb(x[:6], epsilon=show_epsilon, target=y[:6])
        adv_pgd = pgd.perturb(
            x[:6],
            radius=show_epsilon,
            step_size=show_epsilon / 4,
            step_num=pgd_steps,
            target=y[:6],
        )
        with torch.no_grad():
            examples = {
                "clean": x[:6, 0],
                "FGSM": adv_fgsm[:, 0],
                "PGD": adv_pgd[:, 0],
                "FGSM - clean": (adv_fgsm - x[:6])[:, 0],
            }
            predictions = {
                name: [CLASSES[int(i)] for i in model(images[:, None]).argmax(1)]
                for name, images in (
                    ("clean", x[:6, 0]),
                    ("FGSM", adv_fgsm[:, 0]),
                    ("PGD", adv_pgd[:, 0]),
                )
            }
    return {
        "epsilons": list(epsilons),
        "accuracy": curves,
        "examples": examples,
        "predictions": predictions,
        "largest pixel change (FGSM)": float((adv_fgsm - x[:6]).abs().max()),
    }


def gaussian_noise(inputs: torch.Tensor, std: float) -> torch.Tensor:
    """An attack is any function of the input and a strength argument."""
    return (inputs + std * torch.randn_like(inputs)).clamp(0, 1)


@demo("MinParamPerturbation: the smallest noise that flips a prediction")
def min_noise(n_images: int = 8, mode: str = "linear", seed: int = 0) -> dict[str, Any]:
    """Search the noise level `std` from 0 upwards until the prediction is wrong.

    MinParamPerturbation tries values of one argument of an attack (`std`
    here) between arg_min and arg_max, either stepping linearly or by binary
    search, and returns the smallest value at which `correct_fn` (by default:
    argmax equals target) fails, together with the perturbed input. Noise
    is random, so `num_attempts` tries each value several times and counts
    any failure.
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]
    finder = robust.MinParamPerturbation(
        forward_func=model,
        attack=gaussian_noise,
        arg_name="std",
        arg_min=0.0,
        arg_max=1.5,
        arg_step=0.05,
        mode=mode,
        # Noise is random: three tries per level, and any failure counts.
        num_attempts=3,
    )
    rows, examples = [], []
    with quiet(), one_thread():
        torch.manual_seed(seed)
        for i in range(n_images):
            image, label = trained["x_val"][i : i + 1], int(trained["y_val"][i])
            perturbed, level = finder.evaluate(image, target=label)
            with torch.no_grad():
                after = None if perturbed is None else int(model(perturbed).argmax())
            rows.append(
                {
                    "image": i,
                    "class": CLASSES[label],
                    "smallest std that flips it": level,
                    "prediction then": None if after is None else CLASSES[after],
                }
            )
            if perturbed is not None and len(examples) < 4:
                examples.append((image[0, 0], perturbed[0, 0], level))
    return {"rows": rows, "examples": examples, "mode": mode}


@demo("AttackComparator: one metric, several attacks")
def compare_attacks(
    epsilon: float = 0.1, noise_std: float = 0.3, n_images: int = 32, seed: int = 0
) -> dict[str, Any]:
    """Run FGSM, PGD, random noise and a flip on the same batch and compare accuracy.

    `add_attack` registers a Perturbation object (FGSM, PGD) or any callable,
    with fixed keyword arguments and the names of evaluate() arguments to
    pass through (`target`, which FGSM and PGD need). Random attacks get
    `num_attempts`; the summary then reports the mean, min and max of the
    metric over attempts. `reset` clears the accumulated summary.
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]
    x, y = trained["x_val"][:n_images], trained["y_val"][:n_images]

    def accuracy(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # The metric gets the model output plus the evaluate() kwargs it names.
        return (output.argmax(1) == target).float().mean()

    comparator = robust.AttackComparator(forward_func=model, metric=accuracy)
    comparator.add_attack(
        robust.FGSM(model, lower_bound=0.0, upper_bound=1.0),
        "FGSM",
        attack_kwargs={"epsilon": epsilon},
        additional_attack_arg_names=["target"],
    )
    comparator.add_attack(
        robust.PGD(model, lower_bound=0.0, upper_bound=1.0),
        "PGD",
        attack_kwargs={"radius": epsilon, "step_size": epsilon / 4, "step_num": 10},
        additional_attack_arg_names=["target"],
    )
    comparator.add_attack(
        gaussian_noise, "Gaussian noise", num_attempts=5, attack_kwargs={"std": noise_std}
    )
    comparator.add_attack(lambda inputs: torch.flip(inputs, dims=[-1]), "mirror left-right")
    comparator.add_attack(lambda inputs: torch.rot90(inputs, 1, dims=(-2, -1)), "rotate 90")
    with quiet(), one_thread():
        torch.manual_seed(seed)
        batch = comparator.evaluate(x, target=y)
        summary = comparator.summary()
    comparator.reset()
    rows = []
    for name, values in summary.items():
        row = {"attack": name}
        row.update({k: float(v) for k, v in values.items()})
        rows.append(row)
    return {
        "rows": rows,
        "keys of evaluate()": list(batch),
        "summary after reset": comparator.summary(),
    }
