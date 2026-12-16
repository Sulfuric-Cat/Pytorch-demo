"""tensordict/05 · tensordict.nn modules and distributions.

A model that reads positional tensors forces every caller to know the order
of its arguments, and every new output to change every caller. A
TensorDictModule instead reads named entries (in_keys) and writes named
entries (out_keys) of a TensorDict, so modules compose by key: a sequence
wires itself from the keys, a policy can add a log-probability entry without
breaking its users, and a sub-graph that produces given keys can be cut out
automatically. The probabilistic modules turn network outputs into
distributions and choose how to read a value from them (sample, mode, mean).

Docs: https://docs.pytorch.org/tensordict/stable/reference/nn.html
      https://docs.pytorch.org/tensordict/stable/tutorials/tensordict_module.html
      https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.nn.ProbabilisticTensorDictModule.html
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo
from torch_tour.training import Step, grad_norm

tensordict = optional_import("tensordict")
tdn = optional_import("tensordict.nn")
tdd = optional_import("tensordict.nn.distributions")
tdn_utils = optional_import("tensordict.nn.utils")

_NN = "tensordict.nn"

TOPIC = Topic(
    id="tensordict/05",
    title="tensordict.nn modules and distributions",
    summary=(
        "TensorDictModule and TensorDictSequential wired by keys, the wrappers (WrapModule, "
        "TensorDictModuleWrapper, dispatch, as_tensordict_module, tensorclass modules), "
        "skipping modules whose outputs exist, probabilistic modules and interaction types, "
        "the distributions and scale mappings of tensordict.nn, CompositeDistribution, and a "
        "small heteroscedastic regression trained end to end on tensordicts."
    ),
    requires=("lib:tensordict",),
    apis=(
        Api(f"{_NN}.TensorDictModule"),
        Api(f"{_NN}.TensorDictModuleBase"),
        Api(f"{_NN}.TensorDictSequential"),
        Api(f"{_NN}.TensorDictSequential.select_subsequence"),
        Api(f"{_NN}.TensorDictModuleWrapper"),
        Api(f"{_NN}.WrapModule"),
        Api(f"{_NN}.dispatch"),
        Api(f"{_NN}.as_tensordict_module"),
        Api(f"{_NN}.TensorClassModuleBase"),
        Api(f"{_NN}.TensorClassModuleWrapper"),
        Api(f"{_NN}.TensorClassModuleBase.as_td_module"),
        Api(f"{_NN}.set_skip_existing"),
        Api(f"{_NN}.skip_existing"),
        Api(f"{_NN}.ProbabilisticTensorDictModule"),
        Api(f"{_NN}.ProbabilisticTensorDictSequential"),
        Api(f"{_NN}.ProbabilisticTensorDictSequential.get_dist"),
        Api(f"{_NN}.ProbabilisticTensorDictSequential.log_prob"),
        Api(f"{_NN}.InteractionType"),
        Api(f"{_NN}.set_interaction_type"),
        Api(f"{_NN}.interaction_type"),
        Api(f"{_NN}.NormalParamExtractor"),
        Api(f"{_NN}.distributions.NormalParamExtractor"),
        Api(f"{_NN}.distributions.AddStateIndependentNormalScale"),
        Api(f"{_NN}.distributions.Delta"),
        Api(f"{_NN}.distributions.OneHotCategorical"),
        Api(f"{_NN}.distributions.TruncatedNormal"),
        Api(f"{_NN}.distributions.CompositeDistribution"),
        Api(f"{_NN}.set_composite_lp_aggregate"),
        Api(f"{_NN}.composite_lp_aggregate"),
        Api(f"{_NN}.mappings"),
        Api(f"{_NN}.biased_softplus"),
        Api(f"{_NN}.inv_softplus"),
        Api(f"{_NN}.utils.expln"),
        Api(f"{_NN}.rand_one_hot"),
    ),
    docs=(
        "https://docs.pytorch.org/tensordict/stable/tutorials/tensordict_module.html",
        "https://docs.pytorch.org/tensordict/stable/reference/nn.html",
        "https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.nn.distributions.CompositeDistribution.html",
    ),
)


def _value_net(hidden: int = 8) -> Any:
    """obs -> hidden -> value, as three keyed modules in a sequence."""
    Mod = tdn.TensorDictModule
    return tdn.TensorDictSequential(
        Mod(nn.Linear(3, hidden), in_keys=["obs"], out_keys=["hidden"]),
        Mod(nn.Tanh(), in_keys=["hidden"], out_keys=[("features", "act")]),
        Mod(nn.Linear(hidden, 1), in_keys=[("features", "act")], out_keys=["value"]),
    )


def _flow(seq: Any) -> list[tuple[str, list[Any], list[Any]]]:
    """(name, in_keys, out_keys) of each module of a sequence, for the diagram."""
    rows = []
    for m in seq.module:
        inner = getattr(m, "module", m)
        rows.append((type(inner).__name__, list(m.in_keys), list(m.out_keys)))
    return rows


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------


@demo("TensorDictModule and TensorDictSequential: modules wired by keys")
def modules_and_keys(batch: int = 4, selected: str = "all") -> dict[str, Any]:
    """Each module names what it reads and writes; a sequence chains them by name.

    The sequence's in_keys are the keys no earlier module produces, its
    out_keys everything produced. `selected_out_keys` trims what is
    returned, and select_subsequence cuts the graph down to the modules
    needed for given outputs.
    """
    seq = _value_net()
    td = tensordict.TensorDict(obs=torch.randn(batch, 3), batch_size=[batch])
    out = seq(td.clone())
    trimmed = tdn.TensorDictSequential(*seq.module, selected_out_keys=["value"])
    sub = seq.select_subsequence(out_keys=["hidden"])
    result: dict[str, Any] = {
        "flow": _flow(seq),
        "seq.in_keys": seq.in_keys,
        "seq.out_keys": seq.out_keys,
        "keys of seq(td)": list(out.keys(True, True)),
        "selected_out_keys=['value']: keys": list(trimmed(td.clone()).keys(True, True)),
        "select_subsequence(out_keys=['hidden']): modules": len(sub.module),
    }
    # A TensorDictModule also takes tensors: by keyword (named after the key)
    # or positionally, and then returns tensors instead of a TensorDict.
    first = seq.module[0]
    result["module(obs=tensor) returns"] = type(first(obs=td["obs"])).__name__
    result["module(tensor) shape"] = list(first(td["obs"]).shape)
    # Writes go into the input TensorDict: modules add keys, they do not copy.
    shared = td.clone()
    result["seq(td) returns the same object"] = seq(shared) is shared
    if selected != "all":
        # A dotted name stands for a nested key: "features.act" is ("features", "act").
        key = tuple(selected.split(".")) if "." in selected else selected
        result[f"select_subsequence(out_keys=['{selected}'])"] = _flow(
            seq.select_subsequence(out_keys=[key])
        )
    return result


@demo("Wrapping functions and classes as tensordict modules")
def wrappers() -> dict[str, Any]:
    """Five ways to bring existing code into a keyed pipeline.

    WrapModule takes a function from TensorDict to TensorDict (reshapes,
    bookkeeping), a TensorDictModuleWrapper subclass changes the forward of
    a module while keeping its keys and parameters, @dispatch lets a
    TensorDict function be called with tensors, @as_tensordict_module turns
    a plain function into a module, and TensorClassModuleBase types the
    input and output with tensorclasses.
    """
    out: dict[str, Any] = {}
    flatten = tdn.WrapModule(lambda td: td.reshape(-1), in_keys=[], out_keys=[])
    td = tensordict.TensorDict(x=torch.zeros(2, 3), batch_size=[2, 3])
    out["WrapModule(reshape(-1)) batch_size"] = list(flatten(td).batch_size)

    class TimesTen(tdn.TensorDictModuleWrapper):
        def forward(self, tensordict: Any) -> Any:
            tensordict = self.td_module(tensordict)
            tensordict["y"] = tensordict["y"] * 10
            return tensordict

    inner = tdn.TensorDictModule(nn.Linear(1, 1), in_keys=["x"], out_keys=["y"])
    wrapped = TimesTen(inner)
    out["TensorDictModuleWrapper keeps keys and parameters"] = (
        wrapped.in_keys,
        wrapped.out_keys,
        sum(p.numel() for p in wrapped.parameters()),
    )

    @tdn.dispatch(source=["x"], dest=["y"])
    def plus_ten(tensordict: Any) -> Any:
        tensordict["y"] = tensordict["x"] + 10
        return tensordict

    out["@dispatch called with a tensor"] = plus_ten(torch.zeros(2)).tolist()
    out["@dispatch called with a TensorDict"] = list(
        plus_ten(tensordict.TensorDict(x=torch.zeros(2))).keys()
    )

    @tdn.as_tensordict_module(in_keys=["a", "b"], out_keys=["total"])
    def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + b

    pair = tensordict.TensorDict(a=torch.ones(2), b=torch.full((2,), 2.0))
    out["@as_tensordict_module: td['total']"] = add(pair)["total"].tolist()

    class Doubler(tdn.TensorDictModuleBase):
        # A hand-written module only needs in_keys, out_keys and forward.
        def __init__(self) -> None:
            super().__init__()
            self.in_keys, self.out_keys = ["x"], ["double"]

        def forward(self, tensordict: Any) -> Any:
            tensordict["double"] = tensordict["x"] * 2
            return tensordict

    out["TensorDictModuleBase subclass"] = Doubler()(tensordict.TensorDict(x=torch.ones(1)))[
        "double"
    ].tolist()

    class Inputs(tensordict.TensorClass):
        a: torch.Tensor
        b: torch.Tensor

    class Outputs(tensordict.TensorClass):
        total: torch.Tensor

    class Adder(tdn.TensorClassModuleBase[Inputs, Outputs]):
        def forward(self, x: Inputs) -> Outputs:
            return Outputs(total=x.a + x.b, batch_size=x.batch_size)

    typed = Adder()(Inputs(a=torch.ones(2), b=torch.ones(2), batch_size=[2]))
    as_td = Adder().as_td_module()
    out["TensorClassModuleBase output"] = (type(typed).__name__, typed.total.tolist())
    out["as_td_module(): type, in_keys, out_keys"] = (
        type(as_td).__name__,
        as_td.in_keys,
        as_td.out_keys,
    )
    out["TensorClassModuleWrapper is what as_td_module returns"] = isinstance(
        as_td, tdn.TensorClassModuleWrapper
    )
    return out


@demo("set_skip_existing: do not recompute what is already there")
def skipping(precomputed: bool = True) -> dict[str, Any]:
    """With skip_existing on, a module whose out_keys are all present returns at once.

    Typical use: a value network whose output was already computed during
    data collection is not run again in the loss. The counter below shows
    how many times each module actually ran.
    """
    calls = {"encoder": 0, "head": 0}

    def counted(name: str, fn: Any) -> Any:
        def run(x: torch.Tensor) -> torch.Tensor:
            calls[name] += 1
            return fn(x)

        return run

    seq = tdn.TensorDictSequential(
        tdn.TensorDictModule(counted("encoder", torch.tanh), in_keys=["obs"], out_keys=["h"]),
        tdn.TensorDictModule(
            counted("head", lambda h: h.sum(-1)), in_keys=["h"], out_keys=["value"]
        ),
    )
    td = tensordict.TensorDict(obs=torch.randn(3, 2), batch_size=[3])
    if precomputed:
        # As if an earlier pass (data collection) had already stored "h".
        td["h"] = torch.zeros(3, 2)
    out: dict[str, Any] = {"skip_existing() outside": tdn.skip_existing()}
    with tdn.set_skip_existing(True):
        out["skip_existing() inside"] = tdn.skip_existing()
        seq(td)
    out["calls with skip_existing on"] = dict(calls)
    calls.update(encoder=0, head=0)
    seq(td.exclude("value"))
    out["calls with it off (the default)"] = dict(calls)
    out["skip_existing() after the block"] = tdn.skip_existing()
    return out


def _policy(seed: int = 0) -> Any:
    """obs -> MLP -> (loc, scale) -> Normal -> action, with the log-probability written too."""
    torch.manual_seed(seed)
    Mod = tdn.TensorDictModule
    return tdn.ProbabilisticTensorDictSequential(
        Mod(nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 2)), ["obs"], ["params"]),
        # NormalParamExtractor splits the last dim in two halves: the first is
        # the mean, the second goes through a positive mapping to be a scale.
        Mod(tdn.NormalParamExtractor(), in_keys=["params"], out_keys=["loc", "scale"]),
        tdn.ProbabilisticTensorDictModule(
            in_keys=["loc", "scale"],
            out_keys=["action"],
            distribution_class=torch.distributions.Normal,
            return_log_prob=True,
        ),
    )


@demo("Probabilistic modules and interaction types")
def interaction(kind: str = "random", samples: int = 500, seed: int = 0) -> dict[str, Any]:
    """The same policy can sample (training, exploration) or act greedily (evaluation).

    set_interaction_type chooses, for a block of code, how every
    probabilistic module reads its distribution: RANDOM samples, MODE /
    MEAN / MEDIAN / DETERMINISTIC read that attribute. Outside the block each
    module uses its own default_interaction_type.
    """
    policy = _policy(seed)
    # One observation repeated: any spread in the actions comes from sampling.
    td = tensordict.TensorDict(obs=torch.zeros(samples, 3), batch_size=[samples])
    with torch.no_grad(), tdn.set_interaction_type(kind):
        active = tdn.interaction_type()
        try:
            out = policy(td)
        except NotImplementedError as err:
            # MEDIAN reads dist.median, which torch.distributions.Normal does
            # not define: the interaction type must suit the distribution.
            return {"interaction_type() inside": str(active), "error": f"{err}"}
        dist = policy.get_dist(td)
    return {
        "interaction_type() inside": str(active),
        "interaction_type() outside": str(tdn.interaction_type()),
        "InteractionType members": [t.name for t in tdn.InteractionType],
        "keys written": list(out.keys()),
        "distribution": f"{type(dist).__name__}, batch_shape={list(dist.batch_shape)}",
        "loc, scale": (out["loc"][0].tolist(), out["scale"][0].tolist()),
        "action std over the batch": out["action"].std(0).tolist(),
        "action[:, 0]": out["action"][:, 0],
        "log_prob matches the written entry": bool(
            torch.allclose(policy.log_prob(out), out["action_log_prob"])
        ),
    }


@demo("The distributions and mappings in tensordict.nn")
def distributions(samples: int = 2000, low: float = -0.5, high: float = 1.5) -> dict[str, Any]:
    """Distributions that torch.distributions lacks, and functions that make a scale positive.

    TruncatedNormal keeps samples in [a, b] (bounded actions), Delta puts all
    its mass on one value (a deterministic policy in a probabilistic API),
    OneHotCategorical samples one-hot vectors (discrete actions as vectors),
    and AddStateIndependentNormalScale learns one scale shared by all inputs.
    """
    g = torch.Generator().manual_seed(0)
    torch.manual_seed(0)  # the distributions' sample() uses the global generator
    trunc = tdd.TruncatedNormal(loc=torch.zeros(samples), scale=torch.ones(samples), a=low, b=high)
    t_samples = trunc.sample()
    normal = torch.randn(samples, generator=g)
    delta = tdd.Delta(torch.tensor([1.0, 2.0]))
    onehot = tdd.OneHotCategorical(logits=torch.tensor([0.0, 1.0, 2.0]))
    counts = onehot.sample((samples,)).sum(0)
    scale_head = tdd.AddStateIndependentNormalScale(scale_shape=(2,))
    loc, scale = scale_head(torch.zeros(4, 2))
    x = torch.tensor([-2.0, 0.0, 2.0])
    return {
        "TruncatedNormal samples": t_samples,
        "normal samples": normal,
        "TruncatedNormal min, max": (float(t_samples.min()), float(t_samples.max())),
        "TruncatedNormal mean (analytic)": float(trunc.mean[0]),
        "Delta.sample(), log_prob(param), log_prob(other)": (
            delta.sample().tolist(),
            float(delta.log_prob(torch.tensor([1.0, 2.0]))),
            float(delta.log_prob(torch.tensor([1.0, 2.5]))),
        ),
        "OneHotCategorical frequencies": (counts / samples).tolist(),
        "softmax of the logits": torch.softmax(torch.tensor([0.0, 1.0, 2.0]), 0).tolist(),
        "OneHotCategorical mode": onehot.mode.tolist(),
        "rand_one_hot(logits)": tdn.rand_one_hot(torch.tensor([0.0, 1.0, 2.0])).tolist(),
        "AddStateIndependentNormalScale: scale, parameters": (
            scale[0].tolist(),
            [list(p.shape) for p in scale_head.parameters()],
        ),
        # Scale mappings: each turns any real number into a valid std.
        "mappings at x = [-2, 0, 2]": {
            name: [round(v, 3) for v in tdn.mappings(name)(x).tolist()]
            for name in ("softplus", "exp", "expln", "biased_softplus_1.0", "relu")
        },
        "biased_softplus(1.0)(0)": float(tdn.biased_softplus(1.0)(torch.zeros(1))),
        "inv_softplus(1.0)": round(float(tdn.inv_softplus(torch.tensor(1.0))), 4),
        "expln(-1), expln(1)": [
            round(v, 4) for v in tdn_utils.expln(torch.tensor([-1.0, 1.0])).tolist()
        ],
        "loc unchanged": bool((loc == 0).all()),
    }


@demo("CompositeDistribution: one distribution over several named actions")
def composite(aggregate: bool = False, batch: int = 4) -> dict[str, Any]:
    """An agent that picks a discrete move and a continuous force needs one joint distribution.

    CompositeDistribution builds one component per entry of a params
    TensorDict and samples a TensorDict. Its log_prob is either one entry
    per component, or their sum when set_composite_lp_aggregate(True) is
    active: the sum is what a policy-gradient loss needs.
    """
    torch.manual_seed(0)
    params = tensordict.TensorDict(
        force={"loc": torch.zeros(batch), "scale": torch.ones(batch)},
        move={"logits": torch.tensor([0.0, 1.0, 2.0]).expand(batch, 3)},
        batch_size=[batch],
    )
    dist = tdd.CompositeDistribution(
        params,
        distribution_map={
            "force": torch.distributions.Normal,
            "move": torch.distributions.Categorical,
        },
    )
    sample = dist.sample()
    # The setting is read when log_prob runs, so only the call inside the block
    # is affected; the context manager restores the previous value on exit.
    with tdn.set_composite_lp_aggregate(aggregate):
        active = tdn.composite_lp_aggregate()
        lp = dist.log_prob(sample)
    by_hand = torch.distributions.Normal(0.0, 1.0).log_prob(
        sample["force"]
    ) + torch.distributions.Categorical(logits=params["move", "logits"]).log_prob(sample["move"])
    total = lp if isinstance(lp, torch.Tensor) else sum(lp.values())
    return {
        "components": list(dist),
        "sample": repr(sample),
        "composite_lp_aggregate() inside / outside": (active, tdn.composite_lp_aggregate()),
        "log_prob type": type(lp).__name__,
        "log_prob": repr(lp) if not isinstance(lp, torch.Tensor) else lp.tolist(),
        "sum equals the sum of the parts": bool(torch.allclose(total, by_hand)),
    }


@dataclass
class FitStep(Step):
    """A training step, plus the predicted band on a grid every 25 steps (else None)."""

    band: dict[str, torch.Tensor] | None = None


def _regression_data(n: int, seed: int) -> Any:
    """y = sin(x) with noise that grows with |x|: a model must learn the mean and the spread."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, generator=g) * 6 - 3
    y = torch.sin(x) + _true_scale(x) * torch.randn(n, 1, generator=g)
    return tensordict.TensorDict(x=x, y=y, batch_size=[n])


def _true_scale(x: torch.Tensor) -> torch.Tensor:
    return 0.05 + 0.25 * x.abs()


@demo("A tiny training loop driven by tensordicts", slow=True, fast={"steps": 20, "n": 64})
def train_gaussian(
    steps: int = 400,
    n: int = 256,
    hidden: int = 32,
    lr: float = 1e-2,
    seed: int = 0,
    writer: Any = None,
) -> Iterator[FitStep]:
    """Fit a mean and a standard deviation by maximizing the likelihood of the data.

    The model is a ProbabilisticTensorDictSequential: the network writes
    loc and scale, and get_dist(td) gives a Normal whose log_prob of the
    target is the training signal. Batches are TensorDicts indexed by one
    random index tensor, so x and y always stay aligned. The metric "NLL of
    the true model" is the loss the true mean and noise would get on this
    data: a reference the training loss approaches.
    """
    data = _regression_data(n, seed)
    floor = float(
        -torch.distributions.Normal(torch.sin(data["x"]), _true_scale(data["x"]))
        .log_prob(data["y"])
        .mean()
    )
    torch.manual_seed(seed)
    Mod = tdn.TensorDictModule
    net = nn.Sequential(
        nn.Linear(1, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2)
    )
    model = tdn.ProbabilisticTensorDictSequential(
        Mod(net, in_keys=["x"], out_keys=["params"]),
        # biased_softplus_0.5_0.01: the scale starts near 0.5 and never drops
        # below 0.01, which keeps the log-likelihood finite early in training.
        Mod(
            tdn.NormalParamExtractor(scale_mapping="biased_softplus_0.5_0.01"),
            in_keys=["params"],
            out_keys=["loc", "scale"],
        ),
        tdn.ProbabilisticTensorDictModule(
            in_keys=["loc", "scale"],
            out_keys=["y_hat"],
            distribution_class=torch.distributions.Normal,
        ),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed + 1)
    grid = tensordict.TensorDict(x=torch.linspace(-3, 3, 100)[:, None], batch_size=[100])
    start = time.perf_counter()
    for step in range(1, steps + 1):
        batch = data[torch.randint(0, n, (64,), generator=g)]
        optimizer.zero_grad(set_to_none=True)
        # The negative log-likelihood penalises a wrong mean less where the
        # predicted scale is large, so the network learns where data is noisy.
        loss = -model.get_dist(batch).log_prob(batch["y"]).mean()
        loss.backward()
        norm = grad_norm(model.parameters())
        optimizer.step()
        band = None
        if step == steps or step % 25 == 0:
            # MEAN reads the distribution's mean instead of sampling.
            with torch.no_grad(), tdn.set_interaction_type("mean"):
                pred = model(grid.clone())
            band = {
                "x": grid["x"][:, 0],
                "loc": pred["loc"][:, 0],
                "scale": pred["scale"][:, 0],
                "data_x": data["x"][:, 0],
                "data_y": data["y"][:, 0],
                "true_scale": _true_scale(grid["x"][:, 0]),
            }
        record = FitStep(
            step=step,
            loss=float(loss.detach()),
            lr=lr,
            grad_norm=norm,
            seconds=time.perf_counter() - start,
            metrics={"NLL of the true model": floor},
            band=band,
        )
        if writer is not None:
            writer.add_scalar("train/nll", record.loss, step)
            writer.add_scalar("train/grad_norm", norm, step)
        yield record
    if writer is not None:
        writer.flush()
