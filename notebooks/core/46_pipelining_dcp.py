import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/46 · Pipelining and distributed checkpoint",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t46_pipelining_dcp as topic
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

    return gated, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    mb_batch = mo.ui.slider(4, 12, value=8, label="batch", show_value=True)
    mb_chunks = mo.ui.slider(1, 6, value=4, label="microbatches", show_value=True)
    mo.hstack([mb_batch, mb_chunks], justify="start", gap=2)
    return mb_batch, mb_chunks


@app.cell
def _(gui, mb_batch, mb_chunks, topic):
    gui.demo(
        topic.microbatches,
        gui.facts(gui.run(topic.microbatches, batch=mb_batch.value, chunks=mb_chunks.value)),
        note="Try a batch that does not divide by the number of microbatches: the sizes differ by at most one.",
    )


@app.cell
def _(gui, mo, topic):
    pp_schedule = mo.ui.dropdown(list(topic.SCHEDULES), value="1F1B", label="schedule")
    pp_world = mo.ui.slider(2, 4, value=2, label="ranks", show_value=True)
    pp_micro = mo.ui.slider(2, 8, value=4, label="microbatches", show_value=True)
    pp_button = gui.run_button("Run one pipeline step")
    mo.hstack([pp_schedule, pp_world, pp_micro, pp_button], justify="start", gap=2)
    return pp_button, pp_micro, pp_schedule, pp_world


@app.cell
def _(gated, gui, mo, pp_button, pp_micro, pp_schedule, pp_world, topic, viz):
    def _show(_p):
        return mo.vstack(
            [
                gui.figure(
                    viz.distributed.pipeline_timeline(_p["timeline"], title=_p["schedule class"])
                ),
                gui.facts({_k: _v for _k, _v in _p.items() if _k != "timeline"}),
            ]
        )

    gui.demo(
        topic.pipeline_schedules,
        gated(
            pp_button,
            topic.pipeline_schedules,
            _show,
            topic.schedule_worker,
            topic.Tap,
            topic.timeline,
            schedule=pp_schedule.value,
            world_size=pp_world.value,
            n_microbatches=pp_micro.value,
        ),
        note="Every action takes one slot here; real forwards, backwards and their input/weight halves take different times, so the bubble fraction is a property of the order, not a measurement. GPipe runs all forwards first and keeps every microbatch's activations alive; 1F1B starts backwards early. The interleaved and zero-bubble schedules give each rank two stages (darker: the later half of the model) and fill the gaps; the zero-bubble ones split backward into input (I) and weight (W) parts.",
    )


@app.cell
def _(gui, mo):
    tracer_micro = mo.ui.slider(1, 8, value=4, label="microbatches", show_value=True)
    tracer_button = gui.run_button("Trace and run")
    mo.hstack([tracer_micro, tracer_button], justify="start", gap=2)
    return tracer_button, tracer_micro


@app.cell
def _(gated, gui, mo, topic, tracer_button, tracer_micro):
    def _show(_t):
        return mo.vstack(
            [
                mo.md("**The root graph `pipeline()` builds (pipe.split_gm.code)**"),
                mo.md(f"```python\n{_t['pipe_split: graph']}\n```"),
                gui.facts({_k: _v for _k, _v in _t.items() if _k != "pipe_split: graph"}),
            ]
        )

    gui.demo(
        topic.tracer_frontend,
        gated(
            tracer_button,
            topic.tracer_frontend,
            _show,
            topic.tracer_worker,
            topic.Marked,
            n_microbatches=tracer_micro.value,
        ),
    )


@app.cell
def _(gui, mo):
    dcp_world = mo.ui.slider(2, 3, value=2, label="ranks that save", show_value=True)
    dcp_button = gui.run_button("Save and load")
    mo.hstack([dcp_world, dcp_button], justify="start", gap=2)
    return dcp_button, dcp_world


@app.cell
def _(dcp_button, dcp_world, gated, gui, mo, topic, viz):
    def _show(_d):
        _n = dcp_world.value + 1
        _rows = _d[f"rows per rank when loaded by {_n} ranks"]
        return mo.vstack(
            [
                mo.md("**Files in the checkpoint folder**"),
                gui.table(_d["files"]),
                mo.md("**What each rank planned to write** (`create_local_plan`)"),
                gui.table(_d["local plans"]),
                gui.facts(
                    {
                        "global plan (keys each rank writes)": _d[
                            "global plan (keys each rank writes)"
                        ],
                        "loaded step, config": _d["loaded step, config"],
                    }
                ),
                mo.md("**.metadata: the chunks of every key**"),
                gui.table(_d["metadata"]),
                mo.md(f"**Loaded by {_n} ranks, Shard(0)**"),
                gui.figure(
                    viz.distributed.rank_tensors(
                        {"rows each rank receives (flattened)": [_r.flatten() for _r in _rows]},
                        cell=0.36,
                    )
                ),
                gui.table(_d[f"read items of the {_n} ranks"]),
                gui.facts(
                    {
                        _k: _v
                        for _k, _v in _d.items()
                        if _k.startswith(("single", "dcp_to", "torch_save"))
                    }
                ),
            ]
        )

    gui.demo(
        topic.dcp_save_load,
        gated(
            dcp_button,
            topic.dcp_save_load,
            _show,
            topic.dcp_save_worker,
            topic.dcp_load_worker,
            topic.RecordingSavePlanner,
            topic.RecordingLoadPlanner,
            world_size=dcp_world.value,
        ),
        note="Every rank plans to write everything it holds; the coordinator's global plan keeps one copy of each replicated value and spreads the writing over the ranks. A plain tensor counts as replicated, so `rank_value` survives from one rank only. Loading with one more rank makes a rank read parts of two stored chunks.",
    )


@app.cell
def _(gui):
    async_button = gui.run_button("Save asynchronously")
    async_button
    return (async_button,)


@app.cell
def _(async_button, gated, gui, topic):
    gui.demo(
        topic.dcp_async,
        gated(
            async_button,
            topic.dcp_async,
            gui.table,
            topic.dcp_async_worker,
            topic.TrainState,
        ),
        note="The checkpoint holds the model as it was when `async_save` was called, although a training step ran while the files were written. Without fsspec installed the fsspec row says skipped.",
    )


if __name__ == "__main__":
    app.run()
