import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="torchrl/04 · Collectors")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchrl import t04_collectors as topic
    from torch_tour.env import Unavailable

    def shown(result, render):
        """Render a result, or pass an Unavailable on for gui.demo to explain."""
        return result if isinstance(result, Unavailable) else render(result)

    return gui, mo, shown, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    basic_fpb = mo.ui.slider(10, 100, step=10, value=40, label="frames_per_batch", show_value=True)
    basic_total = mo.ui.slider(50, 500, step=50, value=200, label="total_frames", show_value=True)
    basic_random = mo.ui.slider(
        0, 200, step=20, value=40, label="init_random_frames", show_value=True
    )
    mo.hstack([basic_fpb, basic_total, basic_random], justify="start", gap=2)
    return basic_fpb, basic_random, basic_total


@app.cell
def _(basic_fpb, basic_random, basic_total, gui, mo, shown, topic, viz):
    _r = gui.run(
        topic.collector_basics,
        frames_per_batch=basic_fpb.value,
        total_frames=basic_total.value,
        init_random_frames=basic_random.value,
    )
    gui.demo(
        topic.collector_basics,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    gui.table(r["batches"]),
                    gui.figure(
                        viz.eco_rl.storage_strip(
                            {"traj id": r["trajectory ids per step"]},
                            title="trajectory id of every collected frame (15-step episodes)",
                            annotate=False,
                        )
                    ),
                    gui.facts(
                        {
                            k: v
                            for k, v in r.items()
                            if k not in ("batches", "trajectory ids per step")
                        }
                    ),
                ]
            ),
        ),
        note="Batches always hold frames_per_batch frames: when total_frames is not a "
        "multiple of it, the collector rounds total_frames up (and warns).",
    )


@app.cell
def _(mo):
    traj_frames = mo.ui.slider(20, 100, step=4, value=48, label="frames", show_value=True)
    traj_len = mo.ui.slider(3, 30, value=10, label="episode length", show_value=True)
    mo.hstack([traj_frames, traj_len], justify="start", gap=2)
    return traj_frames, traj_len


@app.cell
def _(gui, mo, shown, topic, traj_frames, traj_len, viz):
    _r = gui.run(topic.trajectories, frames=traj_frames.value, max_steps=traj_len.value)
    gui.demo(
        topic.trajectories,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    gui.figure(
                        viz.eco_rl.storage_strip(
                            {"traj_ids": r["traj_ids"], "done": r["done"].long()},
                            title="flat batch: trajectory ids and done flags",
                        )
                    ),
                    gui.figure(
                        viz.tensor_heatmap(
                            r["padded mask (True = real step)"].float(),
                            title="split_trajectories mask (1 = real, 0 = padding)",
                        )
                    ),
                    gui.facts(
                        {
                            k: v
                            for k, v in r.items()
                            if k not in ("traj_ids", "done", "padded mask (True = real step)")
                        }
                    ),
                ]
            ),
        ),
        note="The last trajectory is cut by the end of the batch, so its row needs padding. "
        "Episode lengths that do not divide the batch size make the padding visible.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.collector_into_buffer, gui.facts(gui.run(topic.collector_into_buffer)))


@app.cell
def _(gui, mo):
    mp_kind = mo.ui.dropdown(["sync", "async", "async-collector"], value="sync", label="collector")
    mp_workers = mo.ui.slider(2, 4, value=2, label="workers", show_value=True)
    # Worker processes import torch and torchrl: several seconds.
    mp_button = gui.run_button("Start the workers")
    mo.hstack([mp_kind, mp_workers, mp_button], justify="start", gap=2)
    return mp_button, mp_kind, mp_workers


@app.cell
def _(gui, mo, mp_button, mp_kind, mp_workers, shown, topic):
    gui.demo(
        topic.multi_process,
        shown(
            gui.run(topic.multi_process, kind=mp_kind.value, workers=mp_workers.value),
            lambda r: mo.vstack(
                [gui.facts({k: v for k, v in r.items() if k != "batches"}), gui.table(r["batches"])]
            ),
        )
        if mp_button.value
        else mo.md("*Press the button to run this demo.*"),
        note="sync: every batch is [workers, frames / workers]. async: flat batches from "
        "one worker at a time, in the order they finish.",
    )


@app.cell
def _(gui, mo):
    sync_scheme = mo.ui.dropdown(
        ["shared memory, atomic", "shared memory, in place", "multiprocess queues"],
        value="shared memory, atomic",
        label="scheme",
    )
    sync_button = gui.run_button("Collect with this scheme")
    mo.hstack([sync_scheme, sync_button], justify="start", gap=2)
    return sync_button, sync_scheme


@app.cell
def _(gui, mo, shown, sync_button, sync_scheme, topic, viz):
    def _render(r):
        _means = {f"batch {row['batch']}": row["mean action"] for row in r["batches"]}
        return mo.vstack(
            [
                gui.figure(viz.bar_chart(_means, ylabel="mean action", title=r["scheme class"])),
                gui.table(r["batches"]),
            ]
        )

    gui.demo(
        topic.weight_sync,
        shown(gui.run(topic.weight_sync, scheme=sync_scheme.value), _render)
        if sync_button.value
        else mo.md("*Press the button to run this demo.*"),
        note="Atomic shared memory and queues switch to 0.5 only after "
        "`update_policy_weights_()`; in-place shared memory switches as soon as the main "
        "process changes the tensor.",
    )


@app.cell
def _(mo):
    eval_bias = mo.ui.slider(
        -1.0, 1.0, step=0.1, value=0.0, label="policy bias (constant action)", show_value=True
    )
    eval_bias
    return (eval_bias,)


@app.cell
def _(eval_bias, gui, topic):
    gui.demo(
        topic.evaluator,
        gui.facts(gui.run(topic.evaluator, bias=eval_bias.value)),
        note="The two evaluations differ because each episode starts from a random point.",
    )


@app.cell
def _(gui, mo):
    prof_frames = mo.ui.slider(100, 2000, step=100, value=400, label="frames", show_value=True)
    prof_button = gui.run_button("Profile in a fresh process")
    mo.hstack([prof_frames, prof_button], justify="start", gap=2)
    return prof_button, prof_frames


@app.cell
def _(gui, mo, prof_button, prof_frames, shown, topic, viz):
    def _render(r):
        _rows = r["named ranges with TORCHRL_PROFILING=1"]
        return mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {row["range"]: row["total ms"] for row in _rows},
                        ylabel="total ms",
                        horizontal=True,
                        title="time inside each named range (nested ranges overlap)",
                    )
                ),
                gui.table(_rows),
                gui.facts({"named ranges in this process": r["named ranges in this process"]}),
            ]
        )

    gui.demo(
        topic.profiling,
        shown(gui.run(topic.profiling, frames=prof_frames.value), _render)
        if prof_button.value
        else mo.md("*Press the button to run this demo.*"),
    )


if __name__ == "__main__":
    app.run()
