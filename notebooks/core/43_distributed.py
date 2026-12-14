import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/43 · Distributed basics on gloo",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t43_distributed as topic
    from torch_tour.env import Unavailable

    def on_ranks(output, *workers):
        """The demo function only launches processes; the code that matters runs
        inside them, so show it under the output."""
        code = mo.vstack([gui.code(worker) for worker in workers])
        return mo.vstack([output, mo.accordion({"Code that runs on every rank": code})])

    def gated(button, fn, render, *workers, **kwargs):
        """Launching processes takes a second or two, so it waits for the button."""
        if not button.value:
            return on_ranks(mo.md("*Press the button to launch the processes.*"), *workers)
        result = gui.run(fn, **kwargs)
        if isinstance(result, Unavailable):
            return result
        return on_ranks(render(result), *workers)

    return Unavailable, gated, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    mo.md("""
    Every demo below starts real processes on this machine (2 to 4 of them), lets them
    form a gloo process group and collects what each rank computed. The launcher is
    `torch_tour.parallel.launch`; the code each rank runs is shown under each result.
    """)


@app.cell
def _(gui, topic):
    gui.demo(topic.backends, gui.table(gui.run(topic.backends)))


@app.cell
def _(gui, mo):
    init_method = mo.ui.dropdown(["tcp", "file", "env", "store"], value="tcp", label="method")
    init_world = mo.ui.slider(2, 4, value=2, label="processes", show_value=True)
    init_button = gui.run_button("Initialize")
    mo.hstack([init_method, init_world, init_button], justify="start", gap=2)
    return init_button, init_method, init_world


@app.cell
def _(gated, gui, init_button, init_method, init_world, topic):
    gui.demo(
        topic.initialization,
        gated(
            init_button,
            topic.initialization,
            gui.table,
            topic.initialization_worker,
            method=init_method.value,
            world_size=init_world.value,
        ),
        note="All four methods end in the same state; only the rendezvous differs. After `destroy_process_group` the rank queries raise.",
    )


@app.cell
def _(gui, mo, topic):
    coll_world = mo.ui.slider(2, 4, value=3, label="processes", show_value=True)
    coll_length = mo.ui.slider(1, 4, value=3, label="tensor length", show_value=True)
    coll_op = mo.ui.dropdown(
        [name for name in topic.COLLECTIVE_NOTES if name != "barrier"],
        value="all_reduce",
        label="draw",
    )
    coll_button = gui.run_button("Run all collectives")
    mo.hstack([coll_world, coll_length, coll_button, coll_op], justify="start", gap=2)
    return coll_button, coll_length, coll_op, coll_world


@app.cell
def _(coll_button, coll_length, coll_world, gui, topic):
    # Kept in its own cell so that choosing another operation to draw does not
    # launch the processes again.
    coll_result = (
        gui.run(topic.collectives, world_size=coll_world.value, length=coll_length.value)
        if coll_button.value
        else None
    )
    return (coll_result,)


@app.cell
def _(Unavailable, coll_op, coll_result, gui, mo, topic, viz):
    def _draw(result):
        if coll_op.value in result["unsupported"]:
            _picture = mo.callout(
                mo.md(f"`{coll_op.value}` on gloo: {result['unsupported'][coll_op.value]}"),
                kind="warn",
            )
        else:
            _op = result["operations"][coll_op.value]
            _picture = gui.figure(
                viz.distributed.rank_tensors(
                    {"before": _op["before"], "after": _op["after"]},
                    title=f"{coll_op.value}: {_op['note']}",
                )
            )
        _summary = gui.table(
            [
                {"collective": _name, "what it does": _info["note"], "gloo": "runs"}
                for _name, _info in result["operations"].items()
            ]
            + [
                {"collective": _name, "what it does": _why, "gloo": "not supported"}
                for _name, _why in result["unsupported"].items()
            ]
        )
        return mo.vstack([_picture, _summary])

    if coll_result is None:
        _out = mo.md("*Press the button to launch the processes.*")
    elif isinstance(coll_result, Unavailable):
        _out = coll_result
    else:
        _out = _draw(coll_result)
    gui.demo(
        topic.collectives,
        _out
        if isinstance(_out, Unavailable)
        else mo.vstack(
            [
                _out,
                mo.accordion({"Code that runs on every rank": gui.code(topic.collectives_worker)}),
            ]
        ),
        note="Rows are ranks. Each rank's data starts at 10 × rank, and equal values share a color, so you can follow where a value travels. A dash means the rank holds nothing there.",
    )


@app.cell
def _(gui, mo):
    ops_world = mo.ui.slider(2, 4, value=2, label="processes", show_value=True)
    ops_button = gui.run_button("Run all_reduce with every op")
    mo.hstack([ops_world, ops_button], justify="start", gap=2)
    return ops_button, ops_world


@app.cell
def _(gated, gui, ops_button, ops_world, topic):
    gui.demo(
        topic.reduce_ops,
        gated(
            ops_button,
            topic.reduce_ops,
            gui.table,
            topic.reduce_ops_worker,
            world_size=ops_world.value,
        ),
        note="The 2.15 docs say AVG needs NCCL; on this build gloo runs it too. PREMUL_SUM is the one gloo rejects.",
    )


@app.cell
def _(gui, mo):
    p2p_world = mo.ui.slider(2, 4, value=2, label="processes", show_value=True)
    p2p_button = gui.run_button("Send messages")
    mo.hstack([p2p_world, p2p_button], justify="start", gap=2)
    return p2p_button, p2p_world


@app.cell
def _(gated, gui, p2p_button, p2p_world, topic):
    gui.demo(
        topic.point_to_point,
        gated(
            p2p_button,
            topic.point_to_point,
            gui.table,
            topic.point_to_point_worker,
            world_size=p2p_world.value,
        ),
    )


@app.cell
def _(gui, mo):
    groups_world = mo.ui.slider(2, 4, value=4, label="processes", show_value=True)
    groups_button = gui.run_button("Create the group")
    mo.hstack([groups_world, groups_button], justify="start", gap=2)
    return groups_button, groups_world


@app.cell
def _(gated, groups_button, groups_world, gui, topic):
    gui.demo(
        topic.groups,
        gated(
            groups_button,
            topic.groups,
            gui.table,
            topic.groups_worker,
            world_size=groups_world.value,
        ),
        note="The group holds the first and the last rank. With 3 or 4 processes the ranks in between are non-members: they get -100 instead of a handle and -1 as their rank in the group.",
    )


@app.cell
def _(gui, mo):
    obj_world = mo.ui.slider(2, 4, value=2, label="processes", show_value=True)
    obj_button = gui.run_button("Run object collectives")
    mo.hstack([obj_world, obj_button], justify="start", gap=2)
    return obj_button, obj_world


@app.cell
def _(gated, gui, obj_button, obj_world, topic):
    gui.demo(
        topic.object_collectives,
        gated(
            obj_button,
            topic.object_collectives,
            gui.table,
            topic.object_collectives_worker,
            world_size=obj_world.value,
        ),
        note="Convenient for configuration and metrics. Tensors belong in the tensor collectives: here they would be pickled.",
    )


@app.cell
def _(mo):
    store_waits = mo.ui.switch(value=False, label="also time out on FileStore (adds about 2 s)")
    store_waits
    return (store_waits,)


@app.cell
def _(gui, store_waits, topic):
    gui.demo(
        topic.key_value_stores,
        gui.table(gui.run(topic.key_value_stores, file_store_waits=store_waits.value)),
        note="Values come back as bytes. Differences worth noticing: the error types on a timeout, and `delete_key` on a FileStore.",
    )


@app.cell
def _(gui, mo):
    mb_world = mo.ui.slider(2, 4, value=2, label="processes", show_value=True)
    mb_seconds = mo.ui.slider(0.5, 3.0, step=0.5, value=1.0, label="timeout (s)", show_value=True)
    mb_button = gui.run_button("Run with one rank missing")
    mo.hstack([mb_world, mb_seconds, mb_button], justify="start", gap=2)
    return mb_button, mb_seconds, mb_world


@app.cell
def _(gated, gui, mb_button, mb_seconds, mb_world, topic):
    gui.demo(
        topic.monitored_barrier_report,
        gated(
            mb_button,
            topic.monitored_barrier_report,
            gui.table,
            topic.monitored_barrier_worker,
            world_size=mb_world.value,
            seconds=mb_seconds.value,
        ),
        note="The last rank sleeps instead of calling the barrier. Rank 0 names it; ranks in between only learn that rank 0 gave up.",
    )


@app.cell
def _(gui, mo, topic):
    debug_level = mo.ui.dropdown(list(topic.DEBUG_LEVELS), value="DETAIL", label="level")
    debug_button = gui.run_button("Run the buggy all_reduce")
    mo.hstack([debug_level, debug_button], justify="start", gap=2)
    return debug_button, debug_level


@app.cell
def _(debug_button, debug_level, gated, gui, mo, topic):
    gui.demo(
        topic.debug_levels,
        gated(
            debug_button,
            topic.debug_levels,
            lambda _r: mo.vstack(
                [
                    gui.table(_r["ranks"]),
                    mo.md("**The three levels**"),
                    gui.table(_r["levels"]),
                ]
            ),
            topic.debug_level_worker,
            level=debug_level.value,
        ),
        note="Rank 0 reduces 2 elements, rank 1 reduces 3. Compare OFF with DETAIL.",
    )


@app.cell
def _(gui):
    profile_button = gui.run_button("Profile two collectives")
    profile_button
    return (profile_button,)


@app.cell
def _(gated, gui, profile_button, topic):
    gui.demo(
        topic.profile_collectives,
        gated(profile_button, topic.profile_collectives, gui.facts, topic.profile_worker),
    )


@app.cell
def _(gui, mo):
    mean_world = mo.ui.slider(2, 4, value=3, label="processes", show_value=True)
    mean_n = mo.ui.slider(10, 2000, step=1, value=1000, label="dataset size", show_value=True)
    mean_button = gui.run_button("Compute the mean on shards")
    mo.hstack([mean_world, mean_n, mean_button], justify="start", gap=2)
    return mean_button, mean_n, mean_world


@app.cell
def _(gated, gui, mean_button, mean_n, mean_world, topic):
    gui.demo(
        topic.distributed_mean,
        gated(
            mean_button,
            topic.distributed_mean,
            gui.facts,
            topic.shard_mean_worker,
            world_size=mean_world.value,
            n=mean_n.value,
        ),
        note="Pick a dataset size that the number of processes does not divide: the shards then differ in size and the mean of local means is off, while the reduced sums stay exact.",
    )


if __name__ == "__main__":
    app.run()
