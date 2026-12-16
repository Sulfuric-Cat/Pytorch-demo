"""torchrl/02 · Transforms and batched environments.

Real tasks rarely come in the shape a policy wants: observations need
normalizing, frames stacking, images resizing, episodes a time limit and
rewards a running sum. TorchRL does all of this with transforms appended to an
environment, and every transform also rewrites the specs, so the rest of the
pipeline (networks, losses, buffers) sees the transformed layout. The second
half runs several environments at once: in one process (SerialEnv), in worker
processes (ParallelEnv) and as an asynchronous pool (AsyncEnvPool).

Docs: https://docs.pytorch.org/rl/stable/reference/envs_transforms.html
      https://docs.pytorch.org/rl/stable/reference/envs_api.html
      https://docs.pytorch.org/rl/stable/tutorials/pendulum.html
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from functools import partial
from typing import Any

import torch

from torch_tour.ecosystem.torchrl.t01_envs_specs import make_grid_world, make_point_mass
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

tensordict = optional_import("tensordict")
torchrl = optional_import("torchrl")
rl_data = optional_import("torchrl.data")
rl_envs = optional_import("torchrl.envs")
T = optional_import("torchrl.envs.transforms")

_T = "torchrl.envs.transforms"
# (category, transform) pairs shown in the gallery; each becomes an Api entry.
_GALLERY_NAMES = (
    "CatFrames",
    "CatTensors",
    "UnsqueezeTransform",
    "SqueezeTransform",
    "FlattenObservation",
    "PermuteTransform",
    "RenameTransform",
    "SelectTransform",
    "ExcludeTransform",
    "UnaryTransform",
    "Hash",
    "ClipTransform",
    "DoubleToFloat",
    "DeviceCastTransform",
    "TensorDictPrimer",
    "TimeMaxPool",
    "RewardSum",
    "RewardScaling",
    "RewardClipping",
    "BinarizeReward",
    "SignTransform",
    "LineariseRewards",
    "TargetReturn",
    "ExpandAs",
    "StepCounter",
    "InitTracker",
    "TrajCounter",
    "Timer",
    "NoopResetEnv",
    "FrameSkipTransform",
    "TerminateTransform",
    "RandomTruncationTransform",
    "ConditionalSkip",
    "FiniteTensorDictCheck",
    "RemoveEmptySpecs",
    "PolicyVersion",
    "LastAction",
    "ActionScaling",
    "ActionDiscretizer",
    "ActionMask",
)

TOPIC = Topic(
    id="torchrl/02",
    title="Transforms and batched environments",
    summary=(
        "TransformedEnv and a gallery of about 40 transforms by category, each with the "
        "spec entries it adds or changes; ObservationNorm with init_stats and VecNormV2; "
        "episode bookkeeping (StepCounter, RewardSum, InitTracker); reward transforms; "
        "frame stacking; an image pipeline on synthetic pixels with a transform written "
        "from scratch; action transforms; SerialEnv, ParallelEnv and AsyncEnvPool."
    ),
    requires=("lib:torchrl",),
    apis=(
        Api(f"{_T}.TransformedEnv"),
        Api(f"{_T}.TransformedEnv.append_transform"),
        Api(f"{_T}.TransformedEnv.insert_transform"),
        Api(f"{_T}.Transform"),
        Api(f"{_T}.Transform.transform_observation_spec"),
        Api(f"{_T}.Transform.inv"),
        Api(f"{_T}.ObservationTransform"),
        Api(f"{_T}.Compose"),
        Api(f"{_T}.ObservationNorm"),
        Api(f"{_T}.ObservationNorm.init_stats"),
        Api(f"{_T}.VecNormV2"),
        Api(f"{_T}.Reward2GoTransform"),
        Api(f"{_T}.ToTensorImage"),
        Api(f"{_T}.Resize"),
        Api(f"{_T}.GrayScale"),
        Api(f"{_T}.CenterCrop"),
        Api(f"{_T}.Crop"),
        *(Api(f"{_T}.{name}") for name in _GALLERY_NAMES),
        Api("torchrl.envs.SerialEnv"),
        Api("torchrl.envs.ParallelEnv"),
        Api("torchrl.envs.AsyncEnvPool"),
        Api("torchrl.envs.AsyncEnvPool.async_step_send"),
        Api("torchrl.envs.AsyncEnvPool.async_step_recv"),
        Api("torchrl.envs.EnvBase.append_transform"),
        Api("torchrl.set_auto_unwrap_transformed_env"),
        Api("torchrl.auto_unwrap_transformed_env"),
    ),
    docs=(
        "https://docs.pytorch.org/rl/stable/reference/envs_transforms.html",
        "https://docs.pytorch.org/rl/stable/reference/envs_api.html",
        "https://docs.pytorch.org/rl/stable/tutorials/pendulum.html",
        "https://docs.pytorch.org/rl/stable/tutorials/torchrl_envs.html",
    ),
)


def _flat_specs(env: Any) -> dict[str, tuple[tuple[int, ...], str]]:
    """Every leaf of the env's specs as 'group:key' -> (shape, dtype)."""
    out = {}
    for group in ("observation", "reward", "done", "action", "state"):
        spec = getattr(env, f"full_{group}_spec")
        for key, leaf in spec.items(True, True):
            name = ".".join(key) if isinstance(key, tuple) else key
            dtype = str(leaf.dtype).replace("torch.", "") if leaf.dtype is not None else "-"
            out[f"{group}:{name}"] = (tuple(leaf.shape), dtype)
    return out


def _spec_diff(before: dict[str, Any], after: dict[str, Any]) -> str:
    """What a transform did to the specs, in one line."""
    parts = []
    parts += [f"+ {k} {after[k][0]} {after[k][1]}" for k in after if k not in before]
    parts += [f"- {k}" for k in before if k not in after]
    parts += [
        f"~ {k} {before[k][0]} {before[k][1]} -> {after[k][0]} {after[k][1]}"
        for k in after
        if k in before and after[k] != before[k]
    ]
    return "; ".join(parts) or "no spec change (values only)"


def _gallery() -> list[tuple[str, str, Callable[[], Any], Callable[[], Any], str, str]]:
    """(category, name, base env factory, transform factory, key to look at, note)."""
    point = partial(make_point_mass, max_steps=30)
    grid = partial(make_grid_world, max_steps=30)
    unsqueezed = ("obs_2d",)

    def with_2d(t: Any) -> Any:
        # Some transforms need a 2-D observation: make one first.
        return T.Compose(T.UnsqueezeTransform(-2, in_keys=["observation"], out_keys=unsqueezed), t)

    return [
        (
            "observation",
            "CatFrames",
            point,
            lambda: T.CatFrames(N=3, dim=-1, in_keys=["observation"], out_keys=["frames"]),
            "frames",
            "last 3 observations side by side",
        ),
        (
            "observation",
            "CatTensors",
            point,
            lambda: T.CatTensors(
                in_keys=["position", "step_count"], out_key="vector", del_keys=False
            ),
            "vector",
            "",
        ),
        (
            "observation",
            "UnsqueezeTransform",
            point,
            lambda: T.UnsqueezeTransform(-2, in_keys=["observation"], out_keys=["obs_2d"]),
            "obs_2d",
            "",
        ),
        (
            "observation",
            "SqueezeTransform",
            point,
            lambda: with_2d(T.SqueezeTransform(-2, in_keys=["obs_2d"], out_keys=["squeezed"])),
            "squeezed",
            "",
        ),
        (
            "observation",
            "FlattenObservation",
            point,
            lambda: with_2d(T.FlattenObservation(-2, -1, in_keys=["obs_2d"], out_keys=["flat"])),
            "flat",
            "",
        ),
        (
            "observation",
            "PermuteTransform",
            point,
            lambda: with_2d(
                T.PermuteTransform((-1, -2), in_keys=["obs_2d"], out_keys=["permuted"])
            ),
            "permuted",
            "",
        ),
        (
            "observation",
            "RenameTransform",
            point,
            lambda: T.RenameTransform(["observation"], ["obs"], create_copy=True),
            "obs",
            "",
        ),
        (
            "observation",
            "SelectTransform",
            grid,
            lambda: T.SelectTransform("observation", "position", "step_count"),
            "observation",
            "keeps the listed keys (plus reward and done)",
        ),
        (
            "observation",
            "ExcludeTransform",
            grid,
            lambda: T.ExcludeTransform("action_mask"),
            "observation",
            "drops the listed keys",
        ),
        (
            "observation",
            "UnaryTransform",
            point,
            lambda: T.UnaryTransform(
                in_keys=["velocity"], out_keys=["speed"], fn=lambda v: v.norm(dim=-1, keepdim=True)
            ),
            "speed",
            "",
        ),
        (
            "observation",
            "Hash",
            grid,
            lambda: T.Hash(in_keys=["position"], out_keys=["position_hash"]),
            "position_hash",
            "SHA-256 of the entry: a compact key for counting visits",
        ),
        (
            "observation",
            "ClipTransform",
            point,
            lambda: T.ClipTransform(in_keys=["observation"], low=-0.5, high=0.5),
            "observation",
            "values clamped to [-0.5, 0.5]",
        ),
        (
            "observation",
            "DoubleToFloat",
            point,
            lambda: T.DoubleToFloat(),
            "observation",
            "float64 entries become float32 (none here)",
        ),
        (
            "observation",
            "DeviceCastTransform",
            point,
            lambda: T.DeviceCastTransform("cpu"),
            "observation",
            "",
        ),
        (
            "observation",
            "TensorDictPrimer",
            point,
            lambda: T.TensorDictPrimer(hidden=rl_data.Unbounded(shape=(8,))),
            "hidden",
            "adds an entry (e.g. RNN memory) filled at reset",
        ),
        (
            "observation",
            "TimeMaxPool",
            point,
            lambda: T.TimeMaxPool(in_keys=["observation"], T=3),
            "observation",
            "running max over the last T observations",
        ),
        (
            "reward",
            "RewardSum",
            point,
            lambda: T.RewardSum(),
            "episode_reward",
            "return of the episode so far",
        ),
        (
            "reward",
            "RewardScaling",
            point,
            lambda: T.RewardScaling(loc=1.0, scale=0.5),
            "reward",
            "reward * scale + loc",
        ),
        (
            "reward",
            "RewardClipping",
            point,
            lambda: T.RewardClipping(-0.5, 0.0),
            "reward",
            "",
        ),
        (
            "reward",
            "BinarizeReward",
            point,
            lambda: T.BinarizeReward(),
            "reward",
            "",
        ),
        (
            "reward",
            "SignTransform",
            point,
            lambda: T.SignTransform(in_keys=["reward"]),
            "reward",
            "",
        ),
        (
            "reward",
            "LineariseRewards",
            point,
            lambda: T.LineariseRewards(in_keys=["reward"], weights=[2.0]),
            "reward",
            "weighted sum of reward components (multi-objective)",
        ),
        (
            "reward",
            "TargetReturn",
            point,
            lambda: T.TargetReturn(target_return=-10.0),
            "target_return",
            "target return minus the rewards collected (Decision Transformer)",
        ),
        (
            "reward",
            "ExpandAs",
            point,
            lambda: T.ExpandAs("reward", "observation"),
            "reward",
            "reward broadcast to the shape of observation",
        ),
        (
            "episode",
            "StepCounter",
            point,
            lambda: T.StepCounter(max_steps=5, step_count_key="steps"),
            "steps",
            "max_steps=5 sets truncated after 5 steps",
        ),
        (
            "episode",
            "InitTracker",
            point,
            lambda: T.InitTracker(),
            "is_init",
            "",
        ),
        (
            "episode",
            "TrajCounter",
            point,
            lambda: T.TrajCounter(),
            "traj_count",
            "",
        ),
        (
            "episode",
            "Timer",
            point,
            lambda: T.Timer(),
            "time_step",
            "seconds spent in step, policy and reset",
        ),
        (
            "episode",
            "NoopResetEnv",
            point,
            lambda: T.NoopResetEnv(noops=3),
            "step_count",
            "a random number (< noops) of random steps after each reset",
        ),
        (
            "episode",
            "FrameSkipTransform",
            point,
            lambda: T.FrameSkipTransform(frame_skip=2),
            "step_count",
            "repeats _step on the same input: right for stateful simulators, but this "
            "stateless env recomputes one transition (step_count does not advance, "
            "reward doubles)",
        ),
        (
            "episode",
            "TerminateTransform",
            point,
            lambda: T.TerminateTransform(
                lambda td: td["position"].norm(dim=-1, keepdim=True) < 0.3
            ),
            "terminated",
            "terminates when a condition on the data holds",
        ),
        (
            "episode",
            "RandomTruncationTransform",
            point,
            lambda: T.RandomTruncationTransform(4, 6, prob=1.0),
            "truncated",
            "truncates at a random horizon in [4, 6]",
        ),
        (
            "episode",
            "ConditionalSkip",
            point,
            lambda: T.ConditionalSkip(lambda td: td["step_count"] % 2 == 1),
            "step_count",
            "skips the env step when the condition holds",
        ),
        (
            "episode",
            "FiniteTensorDictCheck",
            point,
            lambda: T.FiniteTensorDictCheck(),
            "observation",
            "raises if a NaN or inf appears",
        ),
        (
            "episode",
            "RemoveEmptySpecs",
            point,
            lambda: T.RemoveEmptySpecs(),
            "observation",
            "drops empty Composite entries",
        ),
        (
            "episode",
            "PolicyVersion",
            point,
            lambda: T.PolicyVersion(),
            "policy_version",
            "stamps the policy version on each step",
        ),
        (
            "action",
            "LastAction",
            point,
            lambda: T.LastAction(),
            "last_action",
            "previous action as an observation",
        ),
        (
            "action",
            "ActionScaling",
            point,
            lambda: T.ActionScaling(),
            "action",
            "rescales the policy's action range",
        ),
        (
            "action",
            "ActionDiscretizer",
            point,
            lambda: T.ActionDiscretizer(num_intervals=5),
            "action",
            "continuous action becomes integers (MultiCategorical)",
        ),
        (
            "action",
            "ActionMask",
            grid,
            lambda: T.ActionMask(),
            "action",
            "random actions respect action_mask",
        ),
    ]


@demo("A gallery of transforms and what each does to the specs", fast={"steps": 4})
def transform_gallery(steps: int = 6, seed: int = 0) -> list[dict[str, Any]]:
    """Each transform appended to a fresh env: spec changes and one output value.

    A transform edits data and specs together, which is why a network built from
    `env.observation_spec` after the transforms always gets the right shapes.
    """
    rows = []
    with torch.random.fork_rng(devices=[]), warnings.catch_warnings():
        torch.manual_seed(seed)
        # Some transforms warn about experimental features; the gallery shows
        # them anyway and lists the warning text instead.
        warnings.simplefilter("ignore")
        for category, name, make_env, make_transform, watch, note in _gallery():
            base = make_env()
            before = _flat_specs(base)
            env = rl_envs.TransformedEnv(base, make_transform())
            after = _flat_specs(env)
            # rollout drives the transforms exactly as a collector would.
            data = env.rollout(steps, break_when_any_done=False)
            last = data[-1]
            value = last.get(("next", watch), None)
            if value is None:
                value = last.get(watch, None)
            rows.append(
                {
                    "category": category,
                    "transform": name,
                    "spec changes": _spec_diff(before, after),
                    "watched key": watch,
                    "value at the last step": value,
                    "rollout length": len(data),
                    "note": note,
                }
            )
    return rows


@demo("ObservationNorm.init_stats and VecNormV2", fast={"frames": 100})
def observation_normalization(frames: int = 400, seed: int = 0) -> dict[str, Any]:
    """Two ways to normalize observations, and why they differ.

    ObservationNorm uses a fixed loc and scale computed once by `init_stats`
    from random-policy rollouts: cheap and stable, but frozen. VecNormV2 keeps
    running statistics that adapt while the policy improves, at the price of
    the inputs drifting under the network as it learns.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        raw = make_point_mass(seed=seed).rollout(frames, break_when_any_done=False)
        norm_env = rl_envs.TransformedEnv(
            make_point_mass(seed=seed),
            T.ObservationNorm(in_keys=["observation"], standard_normal=True),
        )
        # init_stats runs num_iter random steps and stores mean and std as loc
        # and scale. reduce_dim=0 averages over time, keeping one value per
        # observation dimension.
        norm_env.transform.init_stats(num_iter=frames, reduce_dim=0, cat_dim=0)
        normed = norm_env.rollout(frames, break_when_any_done=False)
        with warnings.catch_warnings():
            # VecNormV2 warns that batched containers are experimental.
            warnings.simplefilter("ignore")
            vec_env = rl_envs.TransformedEnv(
                make_point_mass(batch_size=(4,), seed=seed), T.VecNormV2(in_keys=["observation"])
            )
            vec = vec_env.rollout(frames // 4, break_when_any_done=False)
    names = ["x", "y", "vx", "vy"]
    return {
        "dims": names,
        "raw mean": raw["observation"].mean(0),
        "raw std": raw["observation"].std(0),
        "ObservationNorm loc": norm_env.transform.loc.clone(),
        "ObservationNorm scale": norm_env.transform.scale.clone(),
        "ObservationNorm mean": normed["observation"].mean(0),
        "ObservationNorm std": normed["observation"].std(0),
        "VecNormV2 mean": vec["observation"].flatten(0, 1).mean(0),
        "VecNormV2 std": vec["observation"].flatten(0, 1).std(0),
        # The env steps from its state entries, so normalizing "observation"
        # leaves the physics alone: position and observation[:2] now differ.
        "state position != normalized observation[:2]": not torch.allclose(
            normed["next", "position"], normed["next", "observation"][..., :2], atol=1e-3
        ),
    }


@demo("Episode bookkeeping: StepCounter, RewardSum, InitTracker, TrajCounter")
def episode_bookkeeping(max_steps: int = 25, steps: int = 80, seed: int = 0) -> dict[str, Any]:
    """The transforms nearly every training script appends.

    StepCounter adds a time limit (it sets `truncated`, not `terminated`),
    RewardSum keeps the running return for logging, InitTracker marks the
    first step of each episode (recurrent policies reset their memory there)
    and TrajCounter numbers the episodes.
    """
    # The base env's own limit is set far away so that only StepCounter ends
    # episodes here; Compose applies its transforms in the order listed.
    env = rl_envs.TransformedEnv(
        make_point_mass(max_steps=1000, seed=seed),
        T.Compose(
            T.StepCounter(max_steps=max_steps, step_count_key="steps"),
            T.RewardSum(),
            T.InitTracker(),
            T.TrajCounter(),
        ),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        data = env.rollout(steps, break_when_any_done=False)
    done = data["next", "done"].squeeze(-1)
    return {
        "steps": data["steps"].squeeze(-1),
        "episode_reward": data["next", "episode_reward"].squeeze(-1),
        "is_init": data["is_init"].squeeze(-1).float(),
        "traj_count": data["traj_count"].squeeze(-1),
        "truncated": data["next", "truncated"].squeeze(-1).float(),
        "terminated": data["next", "terminated"].squeeze(-1).float(),
        "episode ends at": done.nonzero().flatten().tolist(),
        "transform chain": [type(t).__name__ for t in env.transform],
    }


@demo("Reward transforms side by side")
def reward_transforms(steps: int = 40, seed: int = 0) -> dict[str, Any]:
    """The same random trajectory seen through five reward transforms.

    Rescaling or clipping rewards changes the scale of value targets and hence
    of the gradients, so it is one of the first knobs to try when value losses
    explode. Reward2GoTransform is different: it is applied as an inverse
    transform (when data is written to a replay buffer) because the return to
    go needs the future of the trajectory.
    """
    transforms = {
        "raw": None,
        "RewardScaling(loc=1, scale=0.5)": lambda: T.RewardScaling(loc=1.0, scale=0.5),
        "RewardClipping(-0.5, 0)": lambda: T.RewardClipping(-0.5, 0.0),
        "SignTransform": lambda: T.SignTransform(in_keys=["reward"]),
        "BinarizeReward": lambda: T.BinarizeReward(),
    }
    curves = {}
    for name, make in transforms.items():
        env = make_point_mass(max_steps=20, seed=seed)
        if make is not None:
            env = rl_envs.TransformedEnv(env, make())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            data = env.rollout(steps, break_when_any_done=False)
        curves[name] = data["next", "reward"].squeeze(-1).float()
    raw = make_point_mass(max_steps=20, seed=seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        data = raw.rollout(steps, break_when_any_done=False)
    # gamma=0.9: each reward counts 0.9 times as much as the one before it.
    to_go = T.Reward2GoTransform(gamma=0.9, out_keys=["reward_to_go"]).inv(data)
    curves["reward to go (gamma 0.9)"] = to_go["reward_to_go"].squeeze(-1)
    return {
        "curves": curves,
        "episode ends at": data["next", "done"].squeeze(-1).nonzero().flatten().tolist(),
    }


@demo("Frame stacking with CatFrames")
def frame_stacking(frames: int = 4, seed: int = 0) -> dict[str, Any]:
    """CatFrames concatenates the last N observations so a feed-forward policy sees motion.

    At reset there is no history yet; padding="same" repeats the first frame,
    which is why the first rows of the stack are identical.
    """
    env = rl_envs.TransformedEnv(
        make_point_mass(max_steps=8, seed=seed),
        T.CatFrames(N=frames, dim=-1, in_keys=["position"], out_keys=["stacked"]),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        data = env.rollout(12, break_when_any_done=False)
    return {
        # (time, frames * 2): read each row as [oldest x, y, ..., newest x, y].
        "stacked": data["stacked"],
        "spec shape of 'stacked'": tuple(env.observation_spec["stacked"].shape),
        "episode ends at": data["next", "done"].squeeze(-1).nonzero().flatten().tolist(),
    }


def _make_render_class() -> type:
    class RenderPoint(T.Transform):
        """A transform written from scratch: draw the point mass into an RGB image.

        `_apply_transform` maps one input entry to one output entry (it is
        called for every in_key / out_key pair on step and reset), and
        `transform_observation_spec` declares the new entry so that
        check_env_specs, networks and buffers know it exists.
        """

        def __init__(self, size: int = 32) -> None:
            super().__init__(in_keys=["position"], out_keys=["pixels"])
            self.size = size

        def _apply_transform(self, position: torch.Tensor) -> torch.Tensor:
            grid = torch.linspace(-2.0, 2.0, self.size)
            ys, xs = torch.meshgrid(-grid, grid, indexing="ij")
            x, y = position[..., 0, None, None], position[..., 1, None, None]
            blob = torch.exp(-((xs - x) ** 2 + (ys - y) ** 2) / 0.05)
            ring = ((xs**2 + ys**2).sqrt() - 0.5).abs().lt(0.06).float().expand_as(blob)
            rgb = torch.stack([blob, 0.6 * ring, 0.15 + 0.0 * blob], -1)
            # Like a real camera: uint8, height x width x channels.
            return (rgb.clamp(0, 1) * 255).to(torch.uint8)

        def _reset(self, tensordict: Any, tensordict_reset: Any) -> Any:
            # Transforms see reset outputs through _reset, not _call; without
            # this the first observation of every episode would lack pixels.
            return self._call(tensordict_reset)

        def transform_observation_spec(self, observation_spec: Any) -> Any:
            shape = (*observation_spec.shape, self.size, self.size, 3)
            observation_spec["pixels"] = rl_data.Bounded(0, 255, shape=shape, dtype=torch.uint8)
            return observation_spec

    return RenderPoint


_RENDER: list[type] = []


def render_point(size: int = 32) -> Any:
    """A RenderPoint transform (the class is built on first use)."""
    if not _RENDER:
        _RENDER.append(_make_render_class())
    return _RENDER[0](size)


@demo("An image pipeline on synthetic pixels")
def image_pipeline(size: int = 32, crop: int = 16, seed: int = 0) -> dict[str, Any]:
    """Custom pixels, then the standard image transforms one after another.

    ToTensorImage turns uint8 HWC frames into float CHW in [0, 1], the layout
    convolution layers expect; Resize, GrayScale and the crops shrink the
    input; CatFrames on the channel dim stacks a short history.
    """
    chain = T.Compose(
        render_point(size),
        T.ToTensorImage(in_keys=["pixels"]),
        T.Resize(crop, crop, in_keys=["pixels"], out_keys=["resized"]),
        T.GrayScale(in_keys=["resized"], out_keys=["gray"]),
        T.CenterCrop(crop, in_keys=["pixels"], out_keys=["center_crop"]),
        T.Crop(crop, crop, top=0, left=0, in_keys=["pixels"], out_keys=["top_left_crop"]),
        T.CatFrames(N=3, dim=-3, in_keys=["gray"], out_keys=["gray_stack"]),
    )
    env = rl_envs.TransformedEnv(make_point_mass(max_steps=20, seed=seed), chain)
    # Worth running after every custom transform: a wrong
    # transform_observation_spec shows up here, not three topics later.
    rl_envs.check_env_specs(env, seed=seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        data = env.rollout(6)
    keys = ["pixels", "resized", "gray", "center_crop", "top_left_crop", "gray_stack"]
    last = data[-1]["next"]
    return {
        "images": {k: last[k] for k in keys},
        "shapes": {
            k: f"{tuple(last[k].shape)} {str(last[k].dtype).replace('torch.', '')}" for k in keys
        },
        "pipeline": [(type(t).__name__, [str(k) for k in t.out_keys]) for t in chain],
    }


@demo("Composing, inserting and unwrapping transforms")
def composing_transforms() -> dict[str, Any]:
    """How a transform chain is built and edited.

    `append_transform` on a plain env wraps it in a TransformedEnv;
    `insert_transform` puts a transform at a given position, which matters
    because each one sees the output of the previous one. Wrapping a
    TransformedEnv in another one merges the two chains by default
    (auto-unwrap); `set_auto_unwrap_transformed_env(False)` keeps them nested.
    """
    env = make_point_mass().append_transform(T.StepCounter(max_steps=10, step_count_key="steps"))
    env.append_transform(T.RewardSum())
    env.insert_transform(0, T.InitTracker())
    order = [type(t).__name__ for t in env.transform]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the "automatically unwrapped" notice
        merged = rl_envs.TransformedEnv(env, T.DoubleToFloat())
    with torchrl.set_auto_unwrap_transformed_env(False):
        nested = rl_envs.TransformedEnv(env, T.DoubleToFloat())
    return {
        "append_transform on a plain env returns": type(env).__name__,
        "order after insert_transform(0, InitTracker())": order,
        "auto_unwrap_transformed_env() default": torchrl.auto_unwrap_transformed_env(),
        "auto-unwrapped: base_env": type(merged.base_env).__name__,
        "auto-unwrapped: transforms": [type(t).__name__ for t in merged.transform],
        "nested: base_env": type(nested.base_env).__name__,
        "Compose is a Transform": isinstance(env.transform, T.Transform),
        "ObservationTransform is the base of": [
            n
            for n in ("CatFrames", "Resize", "ObservationNorm")
            if issubclass(getattr(T, n), T.ObservationTransform)
        ],
    }


@demo("Action transforms: discretize and mask")
def action_transforms(intervals: int = 5, seed: int = 0) -> dict[str, Any]:
    """Change what the policy outputs, not what the env receives.

    Action transforms work in the inverse direction: the policy writes an
    action that fits the transformed action spec, and the transform maps it
    back to what the base env accepts before `_step` runs.
    """
    discrete = rl_envs.TransformedEnv(
        make_point_mass(seed=seed), T.ActionDiscretizer(num_intervals=intervals)
    )
    masked = rl_envs.TransformedEnv(make_grid_world(seed=seed), T.ActionMask())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        d = discrete.rollout(5)
        m = masked.rollout(30)
    legal = m["action_mask"].gather(-1, m["action"].unsqueeze(-1)).all()
    # transform.inv is the mapping the env applies before stepping: integer
    # k becomes the middle of the k-th of `intervals` equal slices of [-1, 1]
    # (the default sampling strategy, MEDIAN).
    every = torch.arange(intervals).unsqueeze(-1).expand(intervals, 2)
    levels = discrete.transform.inv(tensordict.TensorDict(action=every, batch_size=[intervals]))
    return {
        "base action spec": type(discrete.base_env.action_spec).__name__,
        "discretized action spec": type(discrete.action_spec).__name__,
        "discretized action shape and dtype": (
            tuple(discrete.action_spec.shape),
            str(discrete.action_spec.dtype),
        ),
        "first discrete actions": d["action"][:3].tolist(),
        "force sent to the env for 0, 1, ...": levels["action"][:, 0].tolist(),
        "ActionMask: every random action legal": bool(legal),
        "ActionMask: legal moves at start": m["action_mask"][0].tolist(),
    }


def _timed_rollout(env: Any, steps: int) -> tuple[Any, float]:
    start = time.perf_counter()
    data = env.rollout(steps, break_when_any_done=False)
    return data, time.perf_counter() - start


@demo("SerialEnv, ParallelEnv and AsyncEnvPool", slow=True, fast={"workers": 2, "steps": 10})
def batched_envs(workers: int = 2, steps: int = 50, seed: int = 0) -> dict[str, Any]:
    """Three ways to run several environments, and the batch size each produces.

    SerialEnv steps its envs one after another in this process; ParallelEnv
    starts one process per env (spawn start method, so the factory must be an
    importable top-level function, here `make_point_mass`); AsyncEnvPool lets
    each env step on its own and returns whichever results are ready. For
    envs this cheap, process start-up and data exchange cost more than the
    stepping, so ParallelEnv only pays off for slow simulators.
    """
    # One factory per env, wrapped with partial, gives each its own seed. The
    # specs must match across envs (same max_steps here): the batched env
    # stacks them into one spec, and AsyncEnvPool refuses heterogeneous ones.
    factories = [partial(make_point_mass, seed=seed + i, max_steps=20) for i in range(workers)]
    results: dict[str, Any] = {}

    serial = rl_envs.SerialEnv(workers, factories)
    data, seconds = _timed_rollout(serial, steps)
    results["SerialEnv"] = {
        "batch_size": tuple(serial.batch_size),
        "rollout shape": tuple(data.batch_size),
        "seconds": seconds,
    }
    ends = data["next", "done"].squeeze(-1)
    serial.close()

    start = time.perf_counter()
    # mp_start_method="spawn" is the only start method on Windows and macOS;
    # using it everywhere keeps the demo identical on all platforms.
    parallel = rl_envs.ParallelEnv(workers, factories, mp_start_method="spawn")
    parallel.reset()
    startup = time.perf_counter() - start
    data, seconds = _timed_rollout(parallel, steps)
    parallel.close()
    results["ParallelEnv"] = {
        "batch_size": tuple(parallel.batch_size),
        "rollout shape": tuple(data.batch_size),
        "seconds": seconds,
        "start-up seconds": startup,
    }

    pool = rl_envs.AsyncEnvPool(factories, backend="threading")
    td = pool.reset()
    td["action"] = torch.zeros(workers, 2)
    # Send a step to env 0 only; env_index tells the pool which env it is for.
    part = td[:1]
    pool.async_step_send(part)
    first = pool.async_step_recv(min_get=1)
    data, seconds = _timed_rollout(pool, steps)
    pool.close()
    results["AsyncEnvPool"] = {
        "batch_size": tuple(pool.batch_size),
        "rollout shape": tuple(data.batch_size),
        "seconds": seconds,
        "async step: envs returned": list(first["env_index"]),
    }
    return {
        "runs": results,
        "episode ends per env (SerialEnv)": [e.nonzero().flatten().tolist() for e in ends],
    }
