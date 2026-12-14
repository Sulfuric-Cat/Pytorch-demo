import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/49 · Testing, monitoring and logging",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, tb, viz
    from torch_tour.core import t49_testing_logging as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, tb, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, topic):
    gui.demo(
        topic.default_tolerances,
        gui.table(gui.run(topic.default_tolerances)),
        note="When the two dtypes differ (with `check_dtype=False`), the larger of the two tolerances is used.",
    )


@app.cell
def _(mo):
    tr_rtol = mo.ui.dropdown(
        {"0": 0.0, "1.3e-6 (float32)": 1.3e-6, "1e-4": 1e-4, "1e-2": 1e-2},
        value="1.3e-6 (float32)",
        label="rtol",
    )
    tr_atol = mo.ui.dropdown(
        {"0": 0.0, "1e-7": 1e-7, "1e-5 (float32)": 1e-5, "1e-3": 1e-3},
        value="1e-5 (float32)",
        label="atol",
    )
    mo.hstack([tr_rtol, tr_atol], justify="start", gap=2)
    return tr_atol, tr_rtol


@app.cell
def _(gui, mo, topic, tr_atol, tr_rtol, viz):
    _out = gui.run(topic.tolerance_rule, rtol=tr_rtol.value, atol=tr_atol.value)
    _view = mo.vstack(
        [
            gui.figure(
                viz.perf.tolerance_chart(
                    _out["pairs"],
                    rtol=_out["rtol"],
                    atol=_out["atol"],
                    title="each point is one assert_close call",
                )
            ),
            gui.facts({_k: _v for _k, _v in _out.items() if _k != "pairs"}),
        ]
    )
    gui.demo(
        topic.tolerance_rule,
        _view,
        note="Points under the line pass. The line is flat on the left, where `atol` dominates, and rises with slope one on the right, where `rtol` does. With both at 0 every point fails: only exact equality passes, and the allowed line drops out of the log scale.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.assert_close_checks,
        gui.table(gui.run(topic.assert_close_checks)),
        note="Stride is the odd one out: it is the only check that is off unless you ask for it.",
    )


@app.cell
def _(mo):
    mm_wrong = mo.ui.slider(0, 20, value=3, label="elements to perturb", show_value=True)
    mm_error = mo.ui.dropdown(
        {"1e-6": 1e-6, "1e-5": 1e-5, "1e-3": 1e-3, "1": 1.0}, value="1e-3", label="error added"
    )
    mo.hstack([mm_wrong, mm_error], justify="start", gap=2)
    return mm_error, mm_wrong


@app.cell
def _(gui, mm_error, mm_wrong, mo, topic):
    _out = gui.run(topic.mismatch_message, wrong=mm_wrong.value, error=mm_error.value)
    gui.demo(
        topic.mismatch_message,
        mo.vstack(
            [
                gui.facts(
                    {
                        "perturbed positions": _out["perturbed positions"],
                        "torch.allclose(actual, expected)": _out[
                            "torch.allclose(actual, expected)"
                        ],
                    }
                ),
                mo.md("**assert_close message**"),
                mo.plain_text(_out["assert_close message"]),
                mo.md("**with msg=callable**"),
                mo.plain_text(_out["with msg=callable"]),
            ]
        ),
        note="An error of 1e-6 on values around 1 is within the float32 tolerance, so the message turns into `passes`.",
    )


@app.cell
def _(mo):
    mt_dtype = mo.ui.dropdown(
        [
            "float32",
            "float16",
            "bfloat16",
            "float64",
            "complex64",
            "int64",
            "int8",
            "uint8",
            "bool",
        ],
        value="float32",
        label="dtype",
    )
    mt_range = mo.ui.dropdown(
        {"default for the dtype": None, "[-1, 1)": (-1, 1), "[0, 1000)": (0, 1000)},
        value="default for the dtype",
        label="low, high",
    )
    mo.hstack([mt_dtype, mt_range], justify="start", gap=2)
    return mt_dtype, mt_range


@app.cell
def _(gui, mt_dtype, mt_range, topic):
    _low, _high = mt_range.value if mt_range.value else (None, None)
    gui.demo(
        topic.make_tensor_options,
        gui.facts(gui.run(topic.make_tensor_options, dtype=mt_dtype.value, low=_low, high=_high)),
        note="Try `int8` with `[0, 1000)`: the upper limit is clamped to what int8 can hold.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.testing_replacements, gui.table(gui.run(topic.testing_replacements)))


@app.cell
def _(mo):
    mo.md(
        "## torch.monitor\n\n"
        "A **prototype** API: events, handlers and windowed statistics. The window "
        "demos run in real time, so their numbers change slightly from run to run."
    )


@app.cell
def _(mo):
    me_epochs = mo.ui.slider(1, 8, value=3, label="epochs", show_value=True)
    me_epochs
    return (me_epochs,)


@app.cell
def _(gui, me_epochs, mo, topic):
    _out = gui.run(topic.monitor_events, epochs=me_epochs.value)
    gui.demo(
        topic.monitor_events,
        mo.vstack(
            [
                gui.table(_out["events received"]),
                gui.facts({_k: _v for _k, _v in _out.items() if _k != "events received"}),
            ]
        ),
        note="The bool `best=True` comes back as the float 1.0: torch.monitor stores booleans as numbers.",
    )


@app.cell
def _(mo):
    sw_window = mo.ui.slider(5, 100, step=5, value=25, label="window (ms)", show_value=True)
    sw_samples = mo.ui.slider(10, 200, step=10, value=60, label="values added", show_value=True)
    sw_interval = mo.ui.slider(
        0.5, 5.0, step=0.5, value=2.0, label="pause between adds (ms)", show_value=True
    )
    mo.hstack([sw_window, sw_samples, sw_interval], justify="start", gap=2)
    return sw_interval, sw_samples, sw_window


@app.cell
def _(gui, mo, sw_interval, sw_samples, sw_window, topic, viz):
    _out = gui.run(
        topic.monitor_stat_windows,
        window_ms=sw_window.value,
        samples=sw_samples.value,
        interval_ms=sw_interval.value,
    )
    gui.demo(
        topic.monitor_stat_windows,
        mo.vstack(
            [
                gui.figure(
                    viz.perf.stat_windows(
                        _out["samples"], _out["windows"], title="Stat('latency_ms', ...)"
                    )
                ),
                gui.table(_out["windows"]),
                gui.facts(
                    {
                        _k: _v
                        for _k, _v in _out.items()
                        if _k not in ("samples", "windows", "stat.count after each add")
                    }
                ),
            ]
        ),
        note="`Aggregation.VALUE` was requested too, but no `latency_ms.value` key appears in the events: in torch 2.15 that aggregation is not reported. The last window is shorter: it was logged when the Stat was destroyed.",
    )


@app.cell
def _(mo):
    ms_max = mo.ui.slider(1, 8, value=3, label="max_samples", show_value=True)
    ms_max
    return (ms_max,)


@app.cell
def _(gui, mo, ms_max, topic):
    _out = gui.run(topic.monitor_max_samples, max_samples=ms_max.value)
    gui.demo(
        topic.monitor_max_samples,
        mo.vstack([gui.table(_out["trace"]), gui.facts({"logged events": _out["logged"]})]),
        note="The window is logged as soon as it holds `max_samples` values; `count` drops to 0 and the remaining adds of that window are discarded.",
    )


@app.cell
def _(mo):
    mt_runs = mo.ui.switch(value=False, label="write to runs/core-49 for TensorBoard")
    mt_runs
    return (mt_runs,)


@app.cell
def _(gui, mt_runs, tb, topic):
    _writer = tb.make_writer(topic.TOPIC.id, run="monitor") if mt_runs.value else None
    try:
        _out = gui.run(topic.monitor_tensorboard, writer=_writer)
    finally:
        if _writer is not None:
            _writer.close()
    gui.demo(
        topic.monitor_tensorboard,
        gui.facts(_out),
        note="With the switch on, run `uv run tensorboard --logdir runs` and look for the `step_time_ms` scalars.",
    )


@app.cell
def _(mo):
    mo.md(
        "## torch._logging\n\n"
        "A **beta** API. Compiling takes a moment the first time, so the next demo "
        "waits for its button."
    )


@app.cell
def _(gui, mo):
    cl_level = mo.ui.dropdown(["ERROR", "INFO", "DEBUG"], value="INFO", label="dynamo level")
    cl_artifacts = mo.ui.multiselect(
        ["guards", "recompiles", "graph_code", "graph", "bytecode"],
        value=["guards", "recompiles", "graph_code"],
        label="artifacts",
    )
    cl_button = gui.run_button("Compile and capture")
    mo.hstack([cl_level, cl_artifacts, cl_button], justify="start", gap=2)
    return cl_artifacts, cl_button, cl_level


@app.cell
def _(Unavailable, cl_artifacts, cl_button, cl_level, gui, mo, topic, viz):
    if cl_button.value:
        _res = gui.run(
            topic.capture_compile_logs,
            dynamo_level=cl_level.value,
            artifacts=tuple(cl_artifacts.value),
        )
        if isinstance(_res, Unavailable):
            _out = _res
        else:
            _out = mo.vstack(
                [
                    gui.figure(
                        viz.bar_chart(
                            _res["per source"],
                            ylabel="records",
                            title=f"TORCH_LOGS={_res['equivalent TORCH_LOGS']}",
                            horizontal=True,
                        )
                    ),
                    gui.table(_res["records"]),
                ]
            )
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(
        topic.capture_compile_logs,
        _out,
        note="Artifacts log at DEBUG level but appear whatever the component level is: turning an artifact on is independent of the component's verbosity. Set the level to ERROR to see only the artifacts.",
    )


@app.cell
def _(mo):
    ts_setting = mo.ui.dropdown(
        ["+dynamo,aot,guards", "-dynamo,+inductor", "aot_graphs", "+all", "dynamo,recompiles"],
        value="+dynamo,aot,guards",
        label="TORCH_LOGS",
    )
    ts_setting
    return (ts_setting,)


@app.cell
def _(gui, topic, ts_setting):
    gui.demo(
        topic.torch_logs_syntax,
        gui.facts(gui.run(topic.torch_logs_syntax, setting=ts_setting.value)),
    )


@app.cell
def _(mo):
    wa_calls = mo.ui.slider(1, 10, value=3, label="calls", show_value=True)
    wa_calls
    return (wa_calls,)


@app.cell
def _(gui, topic, wa_calls):
    gui.demo(
        topic.warn_always,
        gui.facts(gui.run(topic.warn_always, calls=wa_calls.value)),
        note="With the flag off, the count is 1 only the first time this process meets the warning, and 0 after that.",
    )


if __name__ == "__main__":
    app.run()
