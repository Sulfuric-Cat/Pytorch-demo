"""opacus/05 · Fast gradient clipping and distributed DP.

Storing every example's gradient costs batch x parameters memory, which is
what limits DP-SGD on large models. Clipping only needs each example's
gradient *norm*, and for linear layers that norm can be computed from the
layer's input and output gradient without ever forming the per-example
gradient ("ghost clipping"). Opacus then runs a second backward pass with
the loss reweighted by the clipping factors. The second half of the topic
runs DP-SGD on two CPU processes: DifferentiallyPrivateDistributedDataParallel
keeps the replicas in sync, and the distributed optimizer adds the noise on
one rank only, so the total noise matches single-process training.

Docs: https://opacus.ai/api/grad_sample_module_fast_gradient_clipping.html
      https://opacus.ai/api/optim/dp_optimizer_fast_gradient_clipping.html
      https://opacus.ai/api/utils/fast_gradient_clipping_utils.html
      https://opacus.ai/api/distributed.html
      https://opacus.ai/api/optim/dp_ddp_optimizer.html
"""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from torch_tour import parallel
from torch_tour.ecosystem.opacus.t01_privacy_engine import (
    DELTA,
    doc,
    mlp,
    moon_splits,
    new_engine,
    one_thread,
    quiet,
)
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

opacus = optional_import("opacus")
optimizers = optional_import("opacus.optimizers")
fgc_utils = optional_import("opacus.utils.fast_gradient_clipping_utils")
distributed = optional_import("opacus.distributed")

_GSMF = "opacus.grad_sample.grad_sample_module_fast_gradient_clipping."
_OPTF = "opacus.optimizers.optimizer_fast_gradient_clipping.DPOptimizerFastGradientClipping"

TOPIC = Topic(
    id="opacus/05",
    title="Fast gradient clipping and distributed DP",
    summary=(
        "GradSampleModuleFastGradientClipping, DPOptimizerFastGradientClipping and "
        "DPLossFastGradientClipping (ghost clipping) against the standard per-sample path: "
        "the same clipped gradient, a fraction of the memory. Then DP-SGD on two CPU "
        "processes with DifferentiallyPrivateDistributedDataParallel and the distributed "
        "flat, per-layer and fast-clipping optimizers over gloo."
    ),
    requires=("lib:opacus",),
    apis=(
        Api(
            "opacus.GradSampleModuleFastGradientClipping",
            url=doc(
                "grad_sample_module_fast_gradient_clipping.html",
                _GSMF + "GradSampleModuleFastGradientClipping",
            ),
        ),
        Api(
            "opacus.optimizers.DPOptimizerFastGradientClipping",
            url=doc("optim/dp_optimizer_fast_gradient_clipping.html", _OPTF),
        ),
        Api(
            "opacus.utils.fast_gradient_clipping_utils.DPLossFastGradientClipping",
            url=doc(
                "utils/fast_gradient_clipping_utils.html",
                "opacus.utils.fast_gradient_clipping_utils.DPLossFastGradientClipping",
            ),
        ),
        Api(
            "opacus.utils.fast_gradient_clipping_utils.DPTensorFastGradientClipping",
            url=doc(
                "utils/fast_gradient_clipping_utils.html",
                "opacus.utils.fast_gradient_clipping_utils.DPTensorFastGradientClipping",
            ),
        ),
        Api(
            "opacus.distributed.DifferentiallyPrivateDistributedDataParallel",
            url=doc(
                "distributed.html",
                "opacus.distributed.DifferentiallyPrivateDistributedDataParallel",
            ),
        ),
        Api(
            "opacus.optimizers.DistributedDPOptimizer",
            url=doc(
                "optim/dp_ddp_optimizer.html",
                "opacus.optimizers.ddpoptimizer.DistributedDPOptimizer",
            ),
        ),
        Api(
            "opacus.optimizers.DistributedDPOptimizerFastGradientClipping",
            url=doc("optim/dp_ddp_optimizer_fast_gradient_clipping.html"),
        ),
        Api("opacus.optimizers.get_optimizer_class", url=doc("optim/optimizers.html")),
        Api(
            "opacus.PrivacyEngine.make_private",
            url=doc("privacy_engine.html", "opacus.privacy_engine.PrivacyEngine.make_private"),
        ),
    ),
    docs=(
        "https://opacus.ai/api/grad_sample_module_fast_gradient_clipping.html",
        "https://opacus.ai/api/distributed.html",
        "https://arxiv.org/abs/2110.05679",
        "https://pytorch.org/blog/clipping-in-opacus/",
    ),
)


def wide_mlp(seed: int = 0, width: int = 256) -> nn.Sequential:
    """A wider MLP, where per-sample gradients take real memory."""
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(2, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 2)
    )


def _bytes(tensors: list[torch.Tensor | None]) -> int:
    return sum(t.numel() * t.element_size() for t in tensors if t is not None)


@demo("Ghost clipping: the same gradient without per-sample gradients")
def ghost_clipping(
    batch: int = 64, width: int = 256, max_grad_norm: float = 0.1, seed: int = 0
) -> dict[str, Any]:
    """Compare the clipped, summed gradient of three paths with noise switched off.

    Standard: GradSampleModule stores p.grad_sample for every parameter,
    DPOptimizer clips and sums. Fast gradient clipping:
    GradSampleModuleFastGradientClipping only keeps per-sample norms
    (p._norm_sample); with `use_ghost_clipping=True` it computes the norms of
    linear layers from activations and output gradients alone. The loss
    must be wrapped in DPLossFastGradientClipping, whose backward first gets
    the norms, then backpropagates again with each example's loss scaled by
    its clipping factor.
    """
    d = moon_splits(seed=seed)
    x, y = d["x"][:batch], d["y"][:batch]
    rows, grads = [], {}
    with one_thread(), quiet():
        model = opacus.GradSampleModule(wide_mlp(seed, width))
        optimizer = optimizers.DPOptimizer(
            torch.optim.SGD(model.parameters(), lr=0.1),
            noise_multiplier=0.0,
            max_grad_norm=max_grad_norm,
            expected_batch_size=batch,
        )
        start = time.perf_counter()
        nn.functional.cross_entropy(model(x), y).backward()
        held = _bytes([p.grad_sample for p in model.parameters()])
        optimizer.pre_step()
        grads["standard"] = torch.cat([p.grad.flatten() for p in model.parameters()])
        rows.append(
            {
                "path": "GradSampleModule + DPOptimizer",
                "per-sample state held (bytes)": held,
                "seconds": time.perf_counter() - start,
            }
        )
        for ghost in (False, True):
            model = opacus.GradSampleModuleFastGradientClipping(
                wide_mlp(seed, width), max_grad_norm=max_grad_norm, use_ghost_clipping=ghost
            )
            optimizer = optimizers.DPOptimizerFastGradientClipping(
                torch.optim.SGD(model.parameters(), lr=0.1),
                noise_multiplier=0.0,
                max_grad_norm=max_grad_norm,
                expected_batch_size=batch,
            )
            criterion = fgc_utils.DPLossFastGradientClipping(
                model, optimizer, nn.CrossEntropyLoss()
            )
            start = time.perf_counter()
            loss = criterion(model(x), y)
            # The criterion returns a DPTensorFastGradientClipping, whose
            # backward runs the two passes.
            loss_type = type(loss).__name__
            loss.backward()
            held = _bytes([getattr(p, "_norm_sample", None) for p in model.parameters()])
            held += _bytes([getattr(p, "grad_sample", None) for p in model.parameters()])
            optimizer.pre_step()
            name = "ghost clipping" if ghost else "fast clipping, no ghost"
            grads[name] = torch.cat([p.grad.flatten() for p in model.parameters()])
            rows.append(
                {
                    "path": f"GradSampleModuleFastGradientClipping ({name})",
                    "per-sample state held (bytes)": held,
                    "seconds": time.perf_counter() - start,
                    "loss type": loss_type,
                }
            )
    for row, key in zip(rows, grads, strict=True):
        row["max |gradient - standard|"] = float((grads[key] - grads["standard"]).abs().max())
    return {
        "rows": rows,
        "parameters": grads["standard"].numel(),
        "batch": batch,
    }


@demo("Ghost clipping through PrivacyEngine")
def ghost_with_engine(epochs: int = 3, seed: int = 0) -> dict[str, Any]:
    """`grad_sample_mode="ghost"` in make_private returns four objects, not three.

    The extra one is the wrapped criterion: training code must call it
    instead of the plain loss function, otherwise the two-pass backward
    never runs. The rest of the loop is unchanged.
    """
    d = moon_splits(seed=seed)
    engine = new_engine("rdp")
    model = mlp(seed)
    with quiet():
        model, optimizer, criterion, train_loader = engine.make_private(
            module=model,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.5, momentum=0.5),
            criterion=nn.CrossEntropyLoss(),
            data_loader=DataLoader(TensorDataset(d["x"], d["y"]), batch_size=25),
            noise_multiplier=1.0,
            max_grad_norm=1.0,
            grad_sample_mode="ghost",
        )
    with one_thread(), quiet():
        for _ in range(epochs):
            for xb, yb in train_loader:
                optimizer.zero_grad()
                # criterion, not nn.functional.cross_entropy: see above.
                criterion(model(xb), yb).backward()
                optimizer.step()
        epsilon = float(engine.get_epsilon(DELTA))
    with torch.no_grad():
        val = float((model(d["x_val"]).argmax(1) == d["y_val"]).float().mean())
    return {
        "model": type(model).__name__,
        "optimizer": type(optimizer).__name__,
        "criterion": type(criterion).__name__,
        "validation accuracy": val,
        "epsilon": epsilon,
    }


# ---------------------------------------------------------------------------
# Distributed: top-level worker functions (spawned processes import them)
# ---------------------------------------------------------------------------

CLIPPING = ("flat", "per_layer", "ghost")


def dp_ddp_worker(
    rank: int, world_size: int, clipping: str, steps: int, seed: int
) -> dict[str, Any]:
    """One rank of private data-parallel training."""
    import warnings

    from opacus import PrivacyEngine
    from opacus.distributed import DifferentiallyPrivateDistributedDataParallel as DPDDP

    warnings.simplefilter("ignore", UserWarning)
    d = moon_splits(seed=seed)
    # Different initial weights per rank, to show that DPDDP's constructor
    # broadcasts rank 0's parameters to everyone.
    model = mlp(seed + rank)
    before = float(sum(p.sum() for p in model.parameters()))
    model = DPDDP(model)
    synced = float(sum(p.sum() for p in model.parameters()))
    engine = PrivacyEngine(accountant="rdp")
    n_params = len(list(model.parameters()))
    kwargs: dict[str, Any] = {}
    if clipping == "per_layer":
        kwargs = {"clipping": "per_layer", "max_grad_norm": [1.0 / n_params**0.5] * n_params}
    elif clipping == "ghost":
        kwargs = {"grad_sample_mode": "ghost", "criterion": nn.CrossEntropyLoss()}
    result = engine.make_private(
        module=model,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.5),
        # The full dataset on every rank: the distributed Poisson sampler
        # gives each rank its own share of each batch.
        data_loader=DataLoader(TensorDataset(d["x"], d["y"]), batch_size=50),
        noise_multiplier=1.0,
        **({"max_grad_norm": 1.0} | kwargs),
        noise_generator=torch.Generator().manual_seed(seed + rank),
    )
    if clipping == "ghost":
        model, optimizer, criterion, train_loader = result
    else:
        model, optimizer, train_loader = result
        criterion = nn.CrossEntropyLoss()
    sizes = []
    for i, (xb, yb) in enumerate(train_loader):
        if i == steps:
            break
        optimizer.zero_grad()
        criterion(model(xb), yb).backward()
        optimizer.step()
        sizes.append(len(xb))
        parallel.report({"rank": rank, "step": i + 1, "local batch": len(xb)})
    return {
        "rank": rank,
        "sum of weights before DPDDP": before,
        "sum of weights after DPDDP": synced,
        "sum of weights after training": float(sum(p.sum() for p in model.parameters())),
        "optimizer": type(optimizer).__name__,
        "sampler": type(train_loader.batch_sampler).__name__,
        "local batch sizes": sizes,
        "epsilon": float(engine.get_epsilon(DELTA)),
    }


@demo(
    "DP-SGD on two processes",
    slow=True,
    requires=("gloo",),
    fast={"steps": 3},
)
def distributed_dp(
    clipping: str = "flat", steps: int = 10, world_size: int = 2, seed: int = 0
) -> dict[str, Any]:
    """Two CPU processes train one private model with gloo.

    Each rank samples its own Poisson batch, computes and clips its
    per-sample gradients locally, and the optimizer all-reduces the clipped
    sums. Noise is added on rank 0 only (DistributedDPOptimizer.add_noise),
    so the averaged update carries one noise draw, like single-process
    DP-SGD. The replicas stay identical: compare the weight sums.
    """
    # The worker is a top-level function: spawned processes import it by name.
    results = parallel.launch(dp_ddp_worker, world_size, (clipping, steps, seed))
    first = results[0]
    return {
        "rows": [{k: v for k, v in r.items() if k != "local batch sizes"} for r in results],
        "local batch sizes": {r["rank"]: r["local batch sizes"] for r in results},
        "replicas identical after training": all(
            abs(r["sum of weights after training"] - first["sum of weights after training"]) < 1e-5
            for r in results
        ),
        "distributed fast-clipping optimizer extends the single-process one": issubclass(
            optimizers.DistributedDPOptimizerFastGradientClipping,
            optimizers.DPOptimizerFastGradientClipping,
        ),
        "optimizer class for this setting": optimizers.get_optimizer_class(
            clipping="per_layer" if clipping == "per_layer" else "flat",
            distributed=True,
            grad_sample_mode="ghost" if clipping == "ghost" else "hooks",
        ).__name__,
    }
