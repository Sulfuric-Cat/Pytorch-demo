import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/39 · Profiler")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t39_profiler as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    op_batch = mo.ui.slider(1, 32, value=8, label="batch", show_value=True)
    op_size = mo.ui.slider(16, 64, step=16, value=32, label="image size", show_value=True)
    op_sort = mo.ui.dropdown(
        ["self_cpu_time_total", "cpu_time_total", "count"],
        value="self_cpu_time_total",
        label="sort by",
    )
    op_top = mo.ui.slider(5, 20, value=10, label="rows", show_value=True)
    mo.hstack([op_batch, op_size, op_sort, op_top], justify="start", gap=2)
    return op_batch, op_size, op_sort, op_top


@app.cell
def _(gui, mo, op_batch, op_size, op_sort, op_top, topic, viz):
    _r = gui.run(
        topic.profile_operators,
        batch=op_batch.value,
        size=op_size.value,
        sort_by=op_sort.value,
        top=op_top.value,
    )
    _rows = _r["rows"]
    gui.demo(
        topic.profile_operators,
        mo.vstack(
            [
                gui.figure(
                    viz.perf.grouped_bars(
                        [_x["name"] for _x in _rows],
                        {
                            "self": [_x["self CPU ms"] for _x in _rows],
                            "total (with callees)": [_x["total CPU ms"] for _x in _rows],
                        },
                        xlabel="CPU time (ms)",
                    )
                ),
                gui.facts({_k: _v for _k, _v in _r.items() if _k not in ("rows", "table")}),
                mo.accordion(
                    {
                        "The same data as rows": gui.table(_rows),
                        "key_averages().table(...)": mo.plain_text(_r["table"]),
                    }
                ),
            ]
        ),
        note="`forward` and `backward` are the `record_function` labels: their total is large, their self time small. Timings change from run to run; the ranking is what to read.",
    )


@app.cell
def _(mo):
    tl_size = mo.ui.slider(16, 64, step=16, value=32, label="image size", show_value=True)
    tl_depth = mo.ui.slider(1, 6, value=4, label="max depth", show_value=True)
    tl_modules = mo.ui.switch(value=True, label="with_stack (module rows)")
    mo.hstack([tl_size, tl_depth, tl_modules], justify="start", gap=2)
    return tl_depth, tl_modules, tl_size


@app.cell
def _(gui, mo, tl_depth, tl_modules, tl_size, topic, viz):
    _r = gui.run(
        topic.profiler_timeline,
        size=tl_size.value,
        max_depth=tl_depth.value,
        modules=tl_modules.value,
    )
    gui.demo(
        topic.profiler_timeline,
        mo.vstack(
            [
                gui.figure(viz.perf.profiler_timeline(_r["events"])),
                gui.facts({_k: _v for _k, _v in _r.items() if _k != "events"}),
                mo.accordion({"Events": gui.table(_r["events"], page_size=10)}),
            ]
        ),
        note="Read it like a trace viewer: time runs to the right, and each bar sits under the event that called it. With `with_stack` on, the model's layers appear as their own row between the label and the operators.",
    )


@app.cell
def _(mo):
    mem_batch = mo.ui.slider(1, 32, value=8, label="batch", show_value=True)
    mem_size = mo.ui.slider(16, 64, step=16, value=32, label="image size", show_value=True)
    mo.hstack([mem_batch, mem_size], justify="start", gap=2)
    return mem_batch, mem_size


@app.cell
def _(gui, mem_batch, mem_size, mo, topic, viz):
    _grad = gui.run(topic.memory_profile, batch=mem_batch.value, size=mem_size.value)
    _nograd = gui.run(
        topic.memory_profile, batch=mem_batch.value, size=mem_size.value, no_grad=True
    )
    # The two runs take different wall time, so the curves are drawn over the
    # event index: the order of allocations is what matters, not the milliseconds.
    _curves = {
        _name: [(_i + 1, _p["live bytes"]) for _i, _p in enumerate(_run["timeline"])]
        for _name, _run in (("grad enabled", _grad), ("no_grad", _nograd))
    }
    gui.demo(
        topic.memory_profile,
        mo.vstack(
            [
                gui.figure(
                    viz.perf.memory_steps(_curves, xlabel="allocation or release event (in order)")
                ),
                gui.facts(
                    {
                        "peak live bytes, grad enabled": _grad["peak live bytes"],
                        "peak live bytes, no_grad": _nograd["peak live bytes"],
                    }
                ),
                mo.md("**Operators by self memory (grad enabled)**"),
                gui.table(_grad["rows"]),
            ]
        ),
        note="Both curves come from the same model and input. With gradients enabled, the activations saved for the backward pass stay alive until the output is dropped.",
    )


@app.cell
def _(mo):
    ssf_batch = mo.ui.slider(1, 32, value=8, label="batch", show_value=True)
    ssf_size = mo.ui.slider(16, 64, step=16, value=32, label="image size", show_value=True)
    mo.hstack([ssf_batch, ssf_size], justify="start", gap=2)
    return ssf_batch, ssf_size


@app.cell
def _(gui, mo, ssf_batch, ssf_size, topic, viz):
    _r = gui.run(topic.shapes_stacks_flops, batch=ssf_batch.value, size=ssf_size.value)
    _mods = [_m for _m in _r["time per module"] if not _m["module"].startswith("Sequential")]
    gui.demo(
        topic.shapes_stacks_flops,
        mo.vstack(
            [
                mo.md("**Time per `nn.Module` call (from `with_stack=True`)**"),
                gui.figure(
                    viz.bar_chart(
                        {_m["module"]: _m["total CPU ms"] for _m in _mods},
                        ylabel="total CPU time (ms)",
                        horizontal=True,
                    )
                ),
                mo.md("**`aten::conv2d` grouped by input shape**"),
                gui.table(_r["conv2d grouped by input shape"]),
                mo.md("**Python stack of the first `conv2d`, innermost first**"),
                mo.plain_text("\n".join(_r["python stack of the first conv2d (innermost first)"])),
                gui.facts(
                    {
                        "flops by operator (with_flops)": _r["flops by operator (with_flops)"],
                        "with_modules=True warns": _r["with_modules=True warns"],
                    }
                ),
            ]
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.export_traces,
        gui.facts(gui.run(topic.export_traces)),
        note="The Chrome trace is the file to keep: Perfetto shows it as an interactive version of the timeline above.",
    )


@app.cell
def _(gui, mo):
    sch_steps = mo.ui.slider(6, 30, value=12, label="training steps", show_value=True)
    sch_wait = mo.ui.slider(0, 4, value=1, label="wait", show_value=True)
    sch_warmup = mo.ui.slider(0, 3, value=1, label="warmup", show_value=True)
    sch_active = mo.ui.slider(1, 4, value=2, label="active", show_value=True)
    sch_repeat = mo.ui.slider(0, 4, value=2, label="repeat (0 = forever)", show_value=True)
    sch_skip = mo.ui.slider(0, 4, value=1, label="skip_first", show_value=True)
    sch_button = gui.run_button("Train and profile")
    mo.hstack(
        [sch_steps, sch_wait, sch_warmup, sch_active, sch_repeat, sch_skip, sch_button],
        justify="start",
        gap=1.5,
        wrap=True,
    )
    return (
        sch_active,
        sch_button,
        sch_repeat,
        sch_skip,
        sch_steps,
        sch_wait,
        sch_warmup,
    )


@app.cell
def _(
    gui,
    mo,
    sch_active,
    sch_button,
    sch_repeat,
    sch_skip,
    sch_steps,
    sch_wait,
    sch_warmup,
    topic,
    viz,
):
    def _render(_records):
        _last = _records[-1]
        return mo.vstack(
            [
                gui.figure(viz.perf.schedule_strip([_s["action"] for _s in _records])),
                gui.facts(
                    {
                        "steps run": _last["step"],
                        "loss": _last["loss"],
                        "trace files written": _last["trace files"],
                        "last trace file": _last["last file"],
                    }
                ),
                gui.table(_last["windows"])
                if _last["windows"]
                else mo.md("*No window finished yet.*"),
            ]
        )

    if sch_button.value:
        from torch_tour import tb as _tb

        _writer = _tb.make_writer(topic.TOPIC.id)
        _records = gui.live(
            topic.scheduled_profiling(
                steps=sch_steps.value,
                wait=sch_wait.value,
                warmup=sch_warmup.value,
                active=sch_active.value,
                repeat=sch_repeat.value,
                skip_first=sch_skip.value,
                writer=_writer,
            ),
            _render,
            every=2,
            title="Training with a profiler schedule",
        )
        _writer.close()
        _out = _render(_records)
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(
        topic.scheduled_profiling,
        _out,
        note="Each cell is one training step. A trace is handed to `on_trace_ready` at every `save` step, which ends a window of `active` recorded steps.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.toggle_collection, gui.facts(gui.run(topic.toggle_collection)))


@app.cell
def _(gui, topic):
    gui.demo(topic.execution_trace, gui.facts(gui.run(topic.execution_trace)))


@app.cell
def _(Unavailable, gui, topic):
    _r = gui.run(topic.accelerator_profile)
    gui.demo(
        topic.accelerator_profile,
        _r if isinstance(_r, Unavailable) else gui.table(_r),
        note="On a machine with a GPU this table is sorted by device time, the column that is all zeros in the first demo on CPU.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.activity_configs, gui.facts(gui.run(topic.activity_configs)))


@app.cell
def _(mo):
    fl_size = mo.ui.slider(16, 128, step=16, value=32, label="image size", show_value=True)
    fl_width = mo.ui.slider(4, 64, step=4, value=8, label="width", show_value=True)
    fl_batch = mo.ui.slider(1, 16, value=1, label="batch", show_value=True)
    mo.hstack([fl_size, fl_width, fl_batch], justify="start", gap=2)
    return fl_batch, fl_size, fl_width


@app.cell
def _(fl_batch, fl_size, fl_width, gui, mo, topic, viz):
    _r = gui.run(topic.flop_counts, batch=fl_batch.value, size=fl_size.value, width=fl_width.value)
    _layers = {_k: _v for _k, _v in _r["per module"].items() if "." in _k}
    gui.demo(
        topic.flop_counts,
        mo.vstack(
            [
                gui.figure(viz.bar_chart(_layers, ylabel="FLOPs", horizontal=True)),
                gui.facts({"total flops": _r["total flops"]}),
                mo.plain_text(_r["table"]),
            ]
        ),
        note="Only layers with a formula appear: the two convolutions and the linear layer. Doubling the width roughly quadruples the second convolution.",
    )


@app.cell
def _(mo):
    cf_rows = mo.ui.slider(1, 64, value=16, label="rows", show_value=True)
    cf_cols = mo.ui.slider(1, 64, value=24, label="cols", show_value=True)
    cf_dim = mo.ui.slider(1, 32, value=8, label="dim", show_value=True)
    mo.hstack([cf_rows, cf_cols, cf_dim], justify="start", gap=2)
    return cf_cols, cf_dim, cf_rows


@app.cell
def _(cf_cols, cf_dim, cf_rows, gui, topic):
    gui.demo(
        topic.custom_flop_formula,
        gui.facts(
            gui.run(
                topic.custom_flop_formula,
                rows=cf_rows.value,
                cols=cf_cols.value,
                dim=cf_dim.value,
            )
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.itt_annotations, gui.facts(gui.run(topic.itt_annotations)))


if __name__ == "__main__":
    app.run()
