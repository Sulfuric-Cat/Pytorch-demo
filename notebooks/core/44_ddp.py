import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/44 · DistributedDataParallel")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t44_ddp as topic
    from torch_tour.env import Unavailable

    def on_ranks(output, *workers):
        """The demo function only launches processes; the code that matters runs
        inside them, so show it under the output."""
        code = mo.vstack([gui.code(worker) for worker in workers])
        return mo.vstack([output, mo.accordion({"Code that runs on every rank": code})])

    def gated(button, fn, render, *workers, **kwargs):
        """Launching processes takes a few seconds, so it waits for the button."""
        if not button.value:
            return on_ranks(mo.md("*Press the button to launch the processes.*"), *workers)
        result = gui.run(fn, **kwargs)
        if isinstance(result, Unavailable):
            return result
        return on_ranks(render(result), *workers)

    return Unavailable, gated, gui, mo, on_ranks, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    shard_world = mo.ui.slider(2, 4, value=2, label="ranks", show_value=True)
    shard_size = mo.ui.slider(6, 20, value=9, label="dataset size", show_value=True)
    shard_shuffle = mo.ui.switch(value=True, label="shuffle")
    shard_drop = mo.ui.switch(value=False, label="drop_last")
    shard_epoch = mo.ui.switch(value=True, label="call set_epoch")
    mo.hstack(
        [shard_world, shard_size, shard_shuffle, shard_drop, shard_epoch], justify="start", gap=2
    )
    return shard_drop, shard_epoch, shard_shuffle, shard_size, shard_world


@app.cell
def _(
    gui,
    mo,
    shard_drop,
    shard_epoch,
    shard_shuffle,
    shard_size,
    shard_world,
    topic,
    viz,
):
    _s = gui.run(
        topic.sampler_shards,
        world_size=shard_world.value,
        dataset_size=shard_size.value,
        shuffle=shard_shuffle.value,
        drop_last=shard_drop.value,
        call_set_epoch=shard_epoch.value,
    )
    gui.demo(
        topic.sampler_shards,
        mo.vstack(
            [
                gui.figure(viz.distributed.sampler_shards(_s["epochs"], _s["dataset_size"])),
                gui.facts({_k: _v for _k, _v in _s.items() if _k not in ("epochs",)}),
            ]
        ),
        note="Each cell is one dataset index, colored by the rank that draws it. A dark outline marks an index a second rank repeats so that all shards are equally long. Switch `set_epoch` off and both epochs come out identical.",
    )


@app.cell
def _(gui, mo):
    train_world = mo.ui.slider(2, 4, value=2, label="processes", show_value=True)
    train_steps = mo.ui.slider(10, 120, step=10, value=40, label="steps", show_value=True)
    train_batch = mo.ui.slider(4, 32, step=4, value=8, label="batch per rank", show_value=True)
    train_lr = mo.ui.slider(0.05, 0.5, step=0.05, value=0.2, label="lr", show_value=True)
    train_tb = mo.ui.switch(value=False, label="log rank 0 to TensorBoard")
    train_button = gui.run_button("Train")
    mo.hstack(
        [train_world, train_steps, train_batch, train_lr, train_tb, train_button],
        justify="start",
        gap=2,
    )
    return (
        train_batch,
        train_button,
        train_lr,
        train_steps,
        train_tb,
        train_world,
    )


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    on_ranks,
    topic,
    train_batch,
    train_button,
    train_lr,
    train_steps,
    train_tb,
    train_world,
    viz,
):
    def _render(records):
        _steps = [_r for _r in records if _r["kind"] == "step"]
        _summary = next((_r for _r in records if _r["kind"] == "summary"), None)
        _series = {
            f"rank {_k}": [_r["loss"] for _r in _steps if _r["rank"] == _k]
            for _k in sorted({_r["rank"] for _r in _steps})
        }
        _parts = []
        if _summary is not None:
            _series["single process, same global batch"] = _summary["reference losses"]
        if _series:
            _parts.append(gui.figure(viz.line_chart(_series, ylabel="loss")))
        if _summary is not None:
            _parts.append(
                gui.facts(
                    {
                        _k: _v
                        for _k, _v in _summary.items()
                        if _k not in ("kind", "reference losses")
                    }
                )
            )
        return mo.vstack(_parts)

    if train_button.value:
        try:
            _records = gui.live(
                topic.ddp_training(
                    world_size=train_world.value,
                    steps=train_steps.value,
                    batch_size=train_batch.value,
                    lr=train_lr.value,
                    tensorboard=train_tb.value,
                ),
                _render,
                every=2 * train_world.value,
                title=f"Training on {train_world.value} processes",
            )
            _out = on_ranks(_render(_records), topic.ddp_train_worker)
        except Unavailable as _err:
            _out = _err
    else:
        _out = on_ranks(
            mo.md("*Press the button to launch the processes.*"), topic.ddp_train_worker
        )
    gui.demo(
        topic.ddp_training,
        _out,
        note="Each rank's curve is the loss on its own shard, so the curves differ. The single-process curve is the loss on the union of the shards: it runs between them, and the final weights match to rounding error.",
    )


@app.cell
def _(gui, mo):
    grad_world = mo.ui.slider(2, 4, value=2, label="processes", show_value=True)
    grad_button = gui.run_button("Run one step")
    mo.hstack([grad_world, grad_button], justify="start", gap=2)
    return grad_button, grad_world


@app.cell
def _(gated, grad_button, grad_world, gui, mo, topic, viz):
    def _draw(_g):
        return mo.vstack(
            [
                gui.figure(
                    viz.distributed.rank_tensors(
                        {
                            "parameters before wrapping": _g["parameters before wrapping"],
                            "after DistributedDataParallel(model)": _g["parameters after wrapping"],
                        },
                        cell=0.75,
                    )
                ),
                gui.figure(
                    viz.distributed.rank_tensors(
                        {
                            "local gradient": _g["local gradient"],
                            "gradient after DDP backward": _g["gradient after DDP backward"],
                        },
                        cell=0.75,
                    )
                ),
                gui.facts(
                    {
                        "mean of local gradients": _g["mean of local gradients"],
                        "max |DDP gradient - mean|": _g["max |DDP gradient - mean|"],
                    }
                ),
            ]
        )

    gui.demo(
        topic.gradient_averaging,
        gated(
            grad_button,
            topic.gradient_averaging,
            _draw,
            topic.gradient_averaging_worker,
            world_size=grad_world.value,
        ),
        note="Top: the ranks start with different weights; wrapping the model copies rank 0's to all. Bottom: backward replaces each rank's own gradient with the mean over ranks.",
    )


@app.cell
def _(gui):
    syncbn_button = gui.run_button("Convert and try SyncBatchNorm")
    syncbn_button
    return (syncbn_button,)


@app.cell
def _(gated, gui, syncbn_button, topic):
    gui.demo(
        topic.sync_batchnorm,
        gated(syncbn_button, topic.sync_batchnorm, gui.table, topic.sync_batchnorm_worker),
    )


@app.cell
def _(gui):
    nosync_button = gui.run_button("Accumulate with no_sync")
    nosync_button
    return (nosync_button,)


@app.cell
def _(gated, gui, mo, nosync_button, topic, viz):
    gui.demo(
        topic.no_sync_accumulation,
        gated(
            nosync_button,
            topic.no_sync_accumulation,
            lambda _n: mo.vstack(
                [
                    gui.figure(
                        viz.distributed.rank_tensors(
                            {
                                "gradient inside no_sync": _n["inside no_sync"],
                                "after the next backward": _n["after the next backward"],
                            },
                            cell=0.75,
                        )
                    ),
                    gui.facts({_k: _v for _k, _v in _n.items() if _k.startswith("ranks")}),
                ]
            ),
            topic.no_sync_worker,
        ),
    )


@app.cell
def _(gui):
    unused_button = gui.run_button("Train with an unused layer")
    unused_button
    return (unused_button,)


@app.cell
def _(gated, gui, topic, unused_button):
    gui.demo(
        topic.unused_parameters,
        gated(
            unused_button,
            topic.unused_parameters,
            gui.table,
            topic.TwoBranches,
            topic.unused_parameters_worker,
        ),
    )


@app.cell
def _(gui):
    ckpt_button = gui.run_button("Save on rank 0, load everywhere")
    ckpt_button
    return (ckpt_button,)


@app.cell
def _(ckpt_button, gated, gui, topic):
    gui.demo(
        topic.rank0_checkpoint,
        gated(ckpt_button, topic.rank0_checkpoint, gui.table, topic.checkpoint_worker),
    )


@app.cell
def _(gui, mo):
    hook_rank = mo.ui.slider(1, 8, value=1, label="PowerSGD rank", show_value=True)
    hook_button = gui.run_button("Run every hook")
    mo.hstack([hook_rank, hook_button], justify="start", gap=2)
    return hook_button, hook_rank


@app.cell
def _(gated, gui, hook_button, hook_rank, mo, topic):
    gui.demo(
        topic.comm_hooks,
        gated(
            hook_button,
            topic.comm_hooks,
            lambda _h: mo.vstack(
                [
                    gui.table(_h["hooks"]),
                    mo.md("**The bucket a hook receives**"),
                    gui.table(_h["first bucket seen by the custom hook"]),
                ]
            ),
            topic.comm_hooks_worker,
            approximation_rank=hook_rank.value,
        ),
        note="Payload is computed from the bucket size and what each hook transmits. Raise the PowerSGD rank: more bytes, less error. The bf16 hooks need CUDA with NCCL or XPU with XCCL. `batched_powerSGD_hook` stops with a bare AssertionError in torch 2.15.0 as soon as it starts compressing.",
    )


@app.cell
def _(gui, mo):
    join_world = mo.ui.slider(2, 4, value=2, label="processes", show_value=True)
    join_batches = mo.ui.slider(1, 6, value=3, label="batches on rank 0", show_value=True)
    join_button = gui.run_button("Train with uneven inputs")
    mo.hstack([join_world, join_batches, join_button], justify="start", gap=2)
    return join_batches, join_button, join_world


@app.cell
def _(gated, gui, join_batches, join_button, join_world, mo, topic):
    gui.demo(
        topic.join_uneven_inputs,
        gated(
            join_button,
            topic.join_uneven_inputs,
            lambda _j: mo.vstack(
                [
                    gui.table(_j["ranks"]),
                    gui.facts({_k: _v for _k, _v in _j.items() if _k != "ranks"}),
                ]
            ),
            topic.join_worker,
            topic.BatchCounter,
            topic.BatchCounterHook,
            world_size=join_world.value,
            base_batches=join_batches.value,
        ),
        note="Rank r has two batches more than rank r - 1. The custom `BatchCounter` arrives at the same total on every rank although the ranks stop at different times.",
    )


@app.cell
def _(gui, mo):
    zero_world = mo.ui.slider(2, 4, value=2, label="processes", show_value=True)
    zero_steps = mo.ui.slider(1, 20, value=5, label="steps", show_value=True)
    zero_button = gui.run_button("Run ZeroRedundancyOptimizer")
    mo.hstack([zero_world, zero_steps, zero_button], justify="start", gap=2)
    return zero_button, zero_steps, zero_world


@app.cell
def _(gated, gui, mo, topic, zero_button, zero_steps, zero_world):
    gui.demo(
        topic.zero_redundancy_optimizer,
        gated(
            zero_button,
            topic.zero_redundancy_optimizer,
            lambda _z: mo.vstack(
                [
                    gui.table(_z["ranks"]),
                    gui.facts({_k: _v for _k, _v in _z.items() if _k != "ranks"}),
                ]
            ),
            topic.zero_worker,
            world_size=zero_world.value,
            steps=zero_steps.value,
        ),
    )


@app.cell
def _(gui, mo):
    local_steps = mo.ui.slider(8, 40, step=4, value=16, label="steps", show_value=True)
    local_warmup = mo.ui.slider(0, 8, value=4, label="warmup_steps", show_value=True)
    local_period = mo.ui.slider(2, 8, value=4, label="period", show_value=True)
    local_button = gui.run_button("Run post-local SGD")
    mo.hstack([local_steps, local_warmup, local_period, local_button], justify="start", gap=2)
    return local_button, local_period, local_steps, local_warmup


@app.cell
def _(
    gated,
    gui,
    local_button,
    local_period,
    local_steps,
    local_warmup,
    mo,
    topic,
    viz,
):
    gui.demo(
        topic.post_local_sgd,
        gated(
            local_button,
            topic.post_local_sgd,
            lambda _p: mo.vstack(
                [
                    gui.figure(
                        viz.line_chart(
                            {"drift": _p["max parameter difference between ranks"]},
                            x=_p["step"],
                            ylabel="max parameter difference between ranks",
                            title="0 while gradients are averaged, sawtooth afterwards",
                        )
                    ),
                    gui.facts({"steps where the ranks agree": _p["steps where the ranks agree"]}),
                ]
            ),
            topic.post_local_sgd_worker,
            steps=local_steps.value,
            warmup_steps=local_warmup.value,
            period=local_period.value,
        ),
    )


@app.cell
def _(mo):
    options_text = mo.ui.text(
        value="--nnodes=1:4 --nproc-per-node=2 --max-restarts=3",
        label="torchrun options",
        full_width=True,
    )
    options_text
    return (options_text,)


@app.cell
def _(gui, options_text, topic):
    gui.demo(
        topic.torchrun_options,
        gui.facts(gui.run(topic.torchrun_options, arguments=options_text.value)),
        note="Nothing is launched here: this is how torchrun reads its command line.",
    )


@app.cell
def _(gui, mo):
    run_nproc = mo.ui.slider(1, 4, value=2, label="--nproc-per-node", show_value=True)
    run_fail = mo.ui.switch(value=False, label="rank 1 crashes in the first attempt")
    run_launch = gui.run_button("Launch with torchrun")
    mo.hstack([run_nproc, run_fail, run_launch], justify="start", gap=2)
    return run_fail, run_launch, run_nproc


@app.cell
def _(gui, mo, run_fail, run_launch, run_nproc, topic):
    def _show(_t):
        return mo.vstack(
            [
                mo.md(f"`{_t['command']}`"),
                gui.table(_t["workers"]),
                gui.facts({_k: _v for _k, _v in _t.items() if _k not in ("command", "workers")}),
                mo.accordion({"train.py": mo.md(f"```python\n{topic.TORCHRUN_SCRIPT}\n```")}),
            ]
        )

    if run_launch.value:
        _t = gui.run(
            topic.torchrun_launch, nproc=run_nproc.value, fail_first_attempt=run_fail.value
        )
        _out = _t if not isinstance(_t, dict) else _show(_t)
    else:
        _out = mo.md("*Press the button to launch torchrun.*")
    gui.demo(
        topic.torchrun_launch,
        _out,
        note="With the crash switched on, only attempt 1 completes and `TORCHELASTIC_RESTART_COUNT` is 1: the agent stopped every worker and started the group again.",
    )


@app.cell
def _(gui):
    spawn_button = gui.run_button("Start ranks with mp.spawn")
    spawn_button
    return (spawn_button,)


@app.cell
def _(gated, gui, spawn_button, topic):
    gui.demo(
        topic.spawn_utility,
        gated(spawn_button, topic.spawn_utility, gui.table, topic.spawn_worker),
    )


if __name__ == "__main__":
    app.run()
