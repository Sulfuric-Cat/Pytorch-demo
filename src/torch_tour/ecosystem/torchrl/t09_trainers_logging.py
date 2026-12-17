"""torchrl/09 · Trainers, loggers, recorders and checkpoints.

The training loops of torchrl/07 and torchrl/08 were written out by hand. For
longer projects TorchRL offers the pieces around such a loop: a Trainer whose
nested collect / optimize loop is extended through hooks, Hydra configuration
dataclasses that describe every component as data, loggers (CSV and
TensorBoard here; W&B, MLflow, Trackio and Ray need their services), video
and TensorDict recorders, and a checkpoint format that resumes a run with its
optimizer, replay buffer, target networks and random state.

Docs: https://docs.pytorch.org/rl/stable/reference/trainers.html
      https://docs.pytorch.org/rl/stable/reference/config.html
      https://docs.pytorch.org/rl/stable/reference/checkpoint.html
      https://docs.pytorch.org/rl/stable/reference/trainers_loggers.html
"""

from __future__ import annotations

import csv
import random
import signal
import tempfile
import threading
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from torch_tour import tb
from torch_tour.ecosystem.torchrl.t01_envs_specs import make_grid_world, make_point_mass
from torch_tour.ecosystem.torchrl.t02_transforms import render_point
from torch_tour.ecosystem.torchrl.t07_ppo import one_thread
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

tensordict = optional_import("tensordict")
td_nn = optional_import("tensordict.nn")
rl_collectors = optional_import("torchrl.collectors")
rl_data = optional_import("torchrl.data")
rb_mod = optional_import("torchrl.data.replay_buffers")
rl_envs = optional_import("torchrl.envs")
rl_modules = optional_import("torchrl.modules")
O = optional_import("torchrl.objectives")  # noqa: E741
trainers = optional_import("torchrl.trainers")
loggers = optional_import("torchrl.record.loggers")
record = optional_import("torchrl.record")
ckpt = optional_import("torchrl.checkpoint")
configs = optional_import("torchrl.trainers.algorithms.configs")
hydra_utils = optional_import("hydra.utils")
omegaconf = optional_import("omegaconf")

_TR = "torchrl.trainers"
_CK = "torchrl.checkpoint"
_CF = "torchrl.trainers.algorithms.configs"

TOPIC = Topic(
    id="torchrl/09",
    title="Trainers, loggers, recorders and checkpoints",
    summary=(
        "A DQN run assembled with torchrl.trainers.Trainer and its hooks (ReplayBufferTrainer, "
        "TargetNetUpdaterHook, UpdateWeights, LogScalar, CountFramesLog, LogValidationReward "
        "and custom ops); the Hydra config dataclasses instantiated into real objects; "
        "CSVLogger and TensorboardLogger with get_logger and generate_exp_name; VideoRecorder, "
        "PixelRenderTransform and TensorDictRecorder on synthetic pixels; Checkpoint, "
        "CheckpointRotation, RunCheckpointer and StopOnSignal for save and resume."
    ),
    requires=("lib:torchrl",),
    apis=(
        Api(f"{_TR}.Trainer"),
        Api(f"{_TR}.Trainer.train"),
        Api(f"{_TR}.Trainer.register_op"),
        Api(f"{_TR}.DefaultOptimizationStepper"),
        Api(f"{_TR}.ReplayBufferTrainer"),
        Api(f"{_TR}.TargetNetUpdaterHook"),
        Api(f"{_TR}.UpdateWeights"),
        Api(f"{_TR}.LogScalar"),
        Api(f"{_TR}.CountFramesLog"),
        Api(f"{_TR}.LogValidationReward"),
        Api(f"{_TR}.TrainerHookBase"),
        Api(f"{_CF}.MLPConfig"),
        Api(f"{_CF}.ReplayBufferConfig"),
        Api(f"{_CF}.LazyTensorStorageConfig"),
        Api(f"{_CF}.RandomSamplerConfig"),
        Api(f"{_CF}.AdamConfig"),
        Api(f"{_CF}.ComposeConfig"),
        Api(f"{_CF}.StepCounterConfig"),
        Api(f"{_CF}.RewardSumConfig"),
        Api(f"{_CF}.DQNLossConfig"),
        Api(f"{_CF}.SoftUpdateConfig"),
        Api(f"{_CF}.CSVLoggerConfig"),
        Api("torchrl.record.loggers.csv.CSVLogger"),
        Api("torchrl.record.loggers.tensorboard.TensorboardLogger"),
        Api("torchrl.record.loggers.get_logger"),
        Api("torchrl.record.loggers.generate_exp_name"),
        Api("torchrl.record.loggers.Logger"),
        Api("torchrl.record.VideoRecorder"),
        Api("torchrl.record.PixelRenderTransform"),
        Api("torchrl.record.TensorDictRecorder"),
        Api(f"{_CK}.Checkpoint"),
        Api(f"{_CK}.Checkpoint.save"),
        Api(f"{_CK}.Checkpoint.load"),
        Api(f"{_CK}.Checkpoint.read_component"),
        Api(f"{_CK}.CheckpointLoadResult"),
        Api(f"{_CK}.GlobalRNGState"),
        Api(f"{_CK}.CheckpointRotation"),
        Api(f"{_CK}.RunCheckpointer"),
        Api(f"{_CK}.StopOnSignal"),
        Api(f"{_CK}.resolve_checkpoint_path"),
    ),
    docs=(
        "https://docs.pytorch.org/rl/stable/reference/trainers.html",
        "https://docs.pytorch.org/rl/stable/reference/config.html",
        "https://docs.pytorch.org/rl/stable/reference/checkpoint.html",
        "https://docs.pytorch.org/rl/stable/reference/trainers_loggers.html",
    ),
)


def _close_csv_files(logger: Any) -> None:
    """CSVLogger keeps one open file per scalar and closes them only when it is
    garbage collected. Windows cannot delete an open file, so close them before
    the temporary folder is removed."""
    for handle in logger.experiment.files.values():
        handle.close()


def _read_csv_scalars(folder: Path) -> dict[str, list[tuple[float, float]]]:
    """CSVLogger writes one file per scalar: rows of `step,value`."""
    out = {}
    for path in sorted(folder.rglob("scalars/*.csv")):
        with path.open() as f:
            out[path.stem] = [(float(step), float(value)) for step, value in csv.reader(f)]
    return out


@demo("A Trainer with hooks", slow=True, fast={"total_frames": 1500})
def trainer_with_hooks(
    total_frames: int = 6000, optim_steps_per_batch: int = 25, seed: int = 0
) -> dict[str, Any]:
    """DQN on the grid world, driven by torchrl.trainers.Trainer.

    The Trainer owns the outer loop (collect a batch) and the inner loop
    (optimization steps); everything else plugs in as hooks registered at
    named stages: the replay buffer stores batches and serves samples, the
    target network follows each step, weights go to the collector, scalars
    go to the logger. `register_op` adds your own function at any stage.
    """
    torch.manual_seed(seed)
    env = rl_envs.TransformedEnv(
        make_grid_world(size=4, max_steps=64, seed=seed), rl_envs.RewardSum()
    )
    qvalue = rl_modules.QValueActor(
        rl_modules.MLP(in_features=16, out_features=4, num_cells=[64]),
        in_keys=["observation"],
        spec=env.action_spec,
    )
    egreedy = rl_modules.EGreedyModule(spec=env.action_spec, annealing_num_steps=total_frames // 2)
    policy = td_nn.TensorDictSequential(qvalue, egreedy)
    collector = rl_collectors.Collector(
        env,
        policy,
        frames_per_batch=100,
        total_frames=total_frames,
        init_random_frames=300,
        auto_register_policy_transforms=False,
    )
    loss = O.DQNLoss(qvalue, action_space=env.action_spec, delay_value=True)
    loss.make_value_estimator(O.ValueEstimators.TD0, gamma=0.95)
    optimizer = torch.optim.Adam(loss.parameters(), lr=1e-3)
    epsilons: list[float] = []
    with tempfile.TemporaryDirectory() as folder, one_thread():
        logger = loggers.CSVLogger(
            exp_name=loggers.generate_exp_name("DQN", "grid"), log_dir=folder
        )
        trainer = trainers.Trainer(
            collector=collector,
            total_frames=total_frames,
            frame_skip=1,
            optim_steps_per_batch=optim_steps_per_batch,
            loss_module=loss,
            optimizer=optimizer,
            # The stepper computes the loss, backpropagates and steps the
            # optimizer; it replaces the "optimizer" hook stage being phased out.
            optimization_stepper=trainers.DefaultOptimizationStepper(),
            logger=logger,
            log_interval=500,
            clip_norm=10.0,
            progress_bar=False,
        )
        hooks = {
            "ReplayBufferTrainer": trainers.ReplayBufferTrainer(
                rl_data.TensorDictReplayBuffer(storage=rb_mod.LazyTensorStorage(10_000)),
                batch_size=64,
                flatten_tensordicts=True,
            ),
            "TargetNetUpdaterHook": trainers.TargetNetUpdaterHook(O.SoftUpdate(loss, eps=0.99)),
            "UpdateWeights": trainers.UpdateWeights(collector, 1),
            "LogScalar": trainers.LogScalar(("next", "reward")),
            "CountFramesLog": trainers.CountFramesLog(frame_skip=1),
            "LogValidationReward": trainers.LogValidationReward(
                record_interval=10,
                record_frames=64,
                policy_exploration=qvalue,
                # The hook dumps recorders found on env.transform, so it needs
                # a TransformedEnv even when no transform is wanted.
                environment=rl_envs.TransformedEnv(
                    make_grid_world(size=4, max_steps=64, seed=seed + 1), rl_envs.RewardSum()
                ),
                exploration_type=rl_envs.ExplorationType.DETERMINISTIC,
            ),
        }
        with warnings.catch_warnings():
            # ReplayBufferTrainer still registers at the "post_loss" stage,
            # which 0.15 announces will be replaced (a FutureWarning).
            warnings.simplefilter("ignore", FutureWarning)
            for name, hook in hooks.items():
                hook.register(trainer, name)
        # A custom op: anneal epsilon once per collected batch.
        trainer.register_op(
            "post_steps", lambda: (egreedy.step(100), epsilons.append(float(egreedy.eps)))
        )
        trainer.train()
        _close_csv_files(logger)
        scalars = _read_csv_scalars(Path(folder))
        files = sorted(
            p.relative_to(folder).as_posix() for p in Path(folder).rglob("*") if p.is_file()
        )
    return {
        "logged scalars": scalars,
        "files the CSVLogger wrote": files,
        "epsilon after each batch": epsilons,
        "hooks are TrainerHookBase": all(
            isinstance(h, trainers.TrainerHookBase) for h in hooks.values()
        ),
        "hooks": list(hooks),
    }


@demo("Loggers: CSV and TensorBoard")
def logging_backends(steps: int = 20, seed: int = 0) -> dict[str, Any]:
    """The same scalars through two Logger backends.

    `generate_exp_name` makes a unique, sortable run name; `get_logger` builds
    any backend from its name, which is how config files choose one. The CSV
    logger goes to a temporary folder; the TensorBoard run goes to the
    project's runs folder so `tensorboard --logdir runs` shows it.
    """
    g = torch.Generator().manual_seed(seed)
    name = loggers.generate_exp_name("demo", "logging")
    values = torch.randn(steps, generator=g).cumsum(0)
    with tempfile.TemporaryDirectory() as folder:
        csv_logger = loggers.get_logger("csv", logger_name=folder, experiment_name=name)
        board = loggers.get_logger(
            "tensorboard", logger_name=str(tb.runs_root() / "torchrl-09"), experiment_name=name
        )
        for step, value in enumerate(values.tolist()):
            # One call per backend: training code talks to the Logger
            # interface and does not care where the numbers end up.
            for logger in (csv_logger, board):
                logger.log_scalar("random_walk", value, step=step)
        csv_logger.log_hparams({"lr": 1e-3, "gamma": 0.99})
        board.experiment.flush()
        _close_csv_files(csv_logger)
        csv_files = sorted(
            p.relative_to(folder).as_posix() for p in Path(folder).rglob("*") if p.is_file()
        )
        read_back = _read_csv_scalars(Path(folder))["random_walk"]
    return {
        "experiment name": name,
        "get_logger('csv') type": type(csv_logger).__name__,
        "get_logger('tensorboard') type": type(board).__name__,
        "TensorboardLogger instance": isinstance(board, loggers.TensorboardLogger),
        "both are Logger": all(isinstance(lg, loggers.Logger) for lg in (csv_logger, board)),
        "CSV files": csv_files,
        "CSV rows read back": len(read_back),
        "values": values,
        "TensorBoard log dir": str(board.log_dir),
    }


@demo("Hydra config dataclasses, instantiated", requires=("lib:hydra",))
def config_dataclasses() -> dict[str, Any]:
    """Every TorchRL component has a dataclass that Hydra can instantiate.

    A config is plain data (`_target_` names the class, the fields its
    arguments), so a whole experiment can live in YAML and be changed from
    the command line. `_partial_=True` configs (optimizers, target updaters)
    become factories that still need the objects only known at run time,
    such as the parameters to optimize.
    """
    instantiate = hydra_utils.instantiate
    buffer_cfg = configs.ReplayBufferConfig(
        storage=configs.LazyTensorStorageConfig(max_size=1000),
        sampler=configs.RandomSamplerConfig(),
        batch_size=32,
    )
    mlp_cfg = configs.MLPConfig(in_features=16, out_features=4, num_cells=[32])
    transforms_cfg = configs.ComposeConfig(
        transforms=[configs.StepCounterConfig(max_steps=64), configs.RewardSumConfig()]
    )
    env = make_grid_world(size=4)
    qvalue = rl_modules.QValueActor(
        instantiate(mlp_cfg), in_keys=["observation"], spec=env.action_spec
    )
    # Objects only known at run time are passed to instantiate as keywords.
    # Config fields must be YAML-friendly: the action space is given by name
    # ("categorical"), not as a spec object, which OmegaConf cannot store.
    loss = instantiate(configs.DQNLossConfig(), value_network=qvalue, action_space="categorical")
    make_updater = instantiate(configs.SoftUpdateConfig(loss_module=None, eps=0.99, tau=None))
    make_optimizer = instantiate(configs.AdamConfig(lr=3e-4))
    optimizer = make_optimizer(loss.parameters())
    with tempfile.TemporaryDirectory() as folder:
        logger = instantiate(configs.CSVLoggerConfig(exp_name="from_config", log_dir=folder))
        logger_type = type(logger).__name__
    buffer = instantiate(buffer_cfg)
    to_yaml = omegaconf.OmegaConf.to_yaml
    structured = omegaconf.OmegaConf.structured
    return {
        "ReplayBufferConfig as YAML": to_yaml(structured(buffer_cfg)),
        "ComposeConfig as YAML": to_yaml(structured(transforms_cfg)),
        "instantiated buffer": f"{type(buffer).__name__} with {type(buffer.storage).__name__}",
        "instantiated MLP": str(instantiate(mlp_cfg)).replace("\n", " "),
        "instantiated transforms": [type(t).__name__ for t in instantiate(transforms_cfg)],
        "instantiated loss": type(loss).__name__,
        "SoftUpdateConfig (partial) then called": type(make_updater(loss_module=loss)).__name__,
        "AdamConfig eps (differs from torch's 1e-8)": optimizer.defaults["eps"],
        "instantiated logger": logger_type,
        "config classes available": sum(name.endswith("Config") for name in dir(configs)),
    }


@demo("Recorders on synthetic pixels")
def recorders(steps: int = 12, size: int = 32, seed: int = 0) -> dict[str, Any]:
    """Render, record and dump a rollout without any simulator package.

    PixelRenderTransform calls a render method of the env (here a drawing
    function attached to the point mass, receiving the TensorDict because the
    env is stateless); VideoRecorder collects the frames and hands them to a
    logger on `dump()`; TensorDictRecorder saves selected entries of every
    k-th step. CSVLogger with video_format="pt" stores videos as tensors, so
    no video encoder is needed.
    """
    painter = render_point(size)
    base = make_point_mass(max_steps=50, seed=seed)
    # Attach a renderer; PixelRenderTransform looks it up by name.
    base.draw = lambda td: painter._apply_transform(td["position"])
    with tempfile.TemporaryDirectory() as folder:
        logger = loggers.CSVLogger(exp_name="video", log_dir=folder, video_format="pt")
        video = record.VideoRecorder(logger, tag="rollout", in_keys=["pixels"])
        saver = record.TensorDictRecorder(
            out_file_base=str(Path(folder) / "steps"), skip=2, in_keys=["position"]
        )
        env = rl_envs.TransformedEnv(
            base,
            rl_envs.Compose(
                record.PixelRenderTransform(
                    out_keys=["pixels"], render_method="draw", pass_tensordict=True
                ),
                video,
                saver,
            ),
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            data = env.rollout(steps)
        video.dump()
        # TorchRL 0.15: TensorDictRecorder.dump() reads `self.tag`, which the
        # constructor never sets, and saves to "<tag>_tensordict.t" relative
        # to the working directory, ignoring out_file_base. Setting the tag
        # to a path inside the temporary folder works around both.
        saver.tag = str(Path(folder) / "rollout")
        saver.dump()
        files = sorted(str(p.relative_to(folder)) for p in Path(folder).rglob("*") if p.is_file())
        video_file = next(Path(folder).rglob("videos/*.pt"))
        frames = torch.load(video_file, weights_only=True)
        saved = torch.load(Path(folder) / "rollout_tensordict.t", weights_only=False)
        saved_shape = tuple(saved.batch_size)
    return {
        "pixels in the rollout": tuple(data["pixels"].shape),
        "files": files,
        "video tensor shape (batch, time, C, H, W)": tuple(frames.shape),
        "video frames": frames[0],
        "TensorDictRecorder saved (every 2nd step)": saved_shape,
    }


def _rng_states() -> tuple[Any, Any, torch.Tensor]:
    return random.getstate(), np.random.get_state(), torch.get_rng_state()  # noqa: NPY002


def _set_rng_states(states: tuple[Any, Any, torch.Tensor]) -> None:
    random.setstate(states[0])
    # GlobalRNGState restores numpy's legacy global generator, so that is
    # the state to put back.
    np.random.set_state(states[1])  # noqa: NPY002
    torch.set_rng_state(states[2])


@demo("Checkpoints: save, resume, rotate, stop safely")
def checkpoints(seed: int = 0) -> dict[str, Any]:
    """Everything a resumed run needs, and the helpers around it.

    A Checkpoint registers live objects by name and stores each one's state
    (state_dict, or dump for replay buffers) without pickling the objects; it
    never rebuilds an architecture, so a resume first builds the same objects
    and then loads into them. Registering the loss rather than only the
    policy keeps the target network too.
    """
    original_rng = _rng_states()
    try:
        torch.manual_seed(seed)
        env = make_grid_world(size=4)
        qvalue = rl_modules.QValueActor(
            rl_modules.MLP(in_features=16, out_features=4, num_cells=[16]),
            in_keys=["observation"],
            spec=env.action_spec,
        )
        loss = O.DQNLoss(qvalue, action_space=env.action_spec, delay_value=True)
        O.SoftUpdate(loss, eps=0.99)
        optimizer = torch.optim.Adam(loss.parameters(), lr=1e-3)
        buffer = rl_data.TensorDictReplayBuffer(storage=rb_mod.LazyTensorStorage(100))
        buffer.extend(env.rollout(10))
        loss(buffer.sample(8))["loss"].backward()
        optimizer.step()
        result: dict[str, Any] = {}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = ckpt.Checkpoint(
                loss_module=loss,
                optimizer=optimizer,
                replay_buffer=buffer,
                rng=ckpt.GlobalRNGState(),
                run_state={"frames": 10, "best_return": -1.5},
            )
            checkpoint.save(root / "run")
            result["components on disk"] = sorted(
                p.name for p in (root / "run" / "components").iterdir()
            )

            # Resume: build the same objects fresh, then load into them.
            fresh_q = rl_modules.QValueActor(
                rl_modules.MLP(in_features=16, out_features=4, num_cells=[16]),
                in_keys=["observation"],
                spec=env.action_spec,
            )
            fresh_loss = O.DQNLoss(fresh_q, action_space=env.action_spec, delay_value=True)
            O.SoftUpdate(fresh_loss, eps=0.99)
            fresh_opt = torch.optim.Adam(fresh_loss.parameters(), lr=1e-3)
            fresh_buffer = rl_data.TensorDictReplayBuffer(storage=rb_mod.LazyTensorStorage(100))
            restored = ckpt.Checkpoint(
                loss_module=fresh_loss,
                optimizer=fresh_opt,
                replay_buffer=fresh_buffer,
                run_state={},
            ).load(
                root / "run", components={"loss_module", "optimizer", "replay_buffer", "run_state"}
            )
            result["CheckpointLoadResult.loaded"] = sorted(restored.loaded)
            result["CheckpointLoadResult.unrequested"] = sorted(restored.unrequested)
            result["run_state value"] = restored.values["run_state"]
            result["same online weights"] = all(
                torch.equal(a, b)
                for a, b in zip(loss.parameters(), fresh_loss.parameters(), strict=True)
            )
            result["same target weights"] = all(
                torch.equal(a, b)
                for a, b in zip(
                    loss.target_value_network_params.values(True, True),
                    fresh_loss.target_value_network_params.values(True, True),
                    strict=True,
                )
            )
            result["optimizer step restored"] = float(fresh_opt.state_dict()["state"][0]["step"])
            result["replay buffer length"] = len(fresh_buffer)
            result["read_component without objects"] = ckpt.Checkpoint().read_component(
                root / "run", "run_state"
            )

            # Rotation: keep the newest two, plus the best by a metric.
            rotation = ckpt.CheckpointRotation(
                root / "rotation", keep_last=2, keep_best=("score", "max")
            )
            for step, score in [(1, 5.0), (2, 9.0), (3, 1.0), (4, 2.0)]:
                rotation.save(ckpt.Checkpoint(policy=qvalue), step=step, metadata={"score": score})
            result["rotation keeps"] = [p.name for p in rotation.checkpoints()]
            result["rotation best"] = rotation.best().name
            result["resolve_checkpoint_path(rotation dir)"] = ckpt.resolve_checkpoint_path(
                root / "rotation"
            ).name

            # RunCheckpointer: scheduled saves for a hand-written loop.
            runner = ckpt.RunCheckpointer(
                ckpt.Checkpoint(policy=qvalue, run_state={"step": 0}),
                directory=root / "loop",
                interval=10,
            )
            result["RunCheckpointer.save(step) wrote at steps"] = [
                step for step in (5, 10, 15, 20) if runner.save(step) is not None
            ]
            again = ckpt.RunCheckpointer(
                ckpt.Checkpoint(policy=fresh_q, run_state={"step": 0}),
                directory=None,
                interval=10,
                resume_path=root / "loop",
            )
            result["RunCheckpointer.restore()"] = again.restore()
        result["StopOnSignal"] = _stop_on_signal()
        return result
    finally:
        # Loading GlobalRNGState or seeding changes the process-wide random
        # state; put it back so the demo leaves no trace.
        _set_rng_states(original_rng)


def _stop_on_signal() -> str:
    """Raise SIGINT inside StopOnSignal and report that the loop would stop.

    Signal handlers can only be installed from the main thread, so the
    demonstration is skipped when a notebook kernel runs cells elsewhere.
    """
    if threading.current_thread() is not threading.main_thread():
        return "skipped: signal handlers can only be installed from the main thread"
    with ckpt.StopOnSignal() as stop:
        signal.raise_signal(signal.SIGINT)
        # The handler only records the request; the loop checks it between batches.
        requested = stop.requested
    return f"SIGINT turned into stop.requested = {requested} (no KeyboardInterrupt)"
