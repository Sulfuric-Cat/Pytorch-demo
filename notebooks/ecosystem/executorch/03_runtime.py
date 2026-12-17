import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="executorch/03 · Python runtime")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.executorch import t03_runtime as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    run_batch = mo.ui.slider(1, 32, value=4, label="batch", show_value=True)
    run_batch
    return (run_batch,)


@app.cell
def _(gui, mo, run_batch, topic):
    _r = gui.run(topic.load_and_run, batch=run_batch.value)
    gui.demo(
        topic.load_and_run,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                mo.md("**MethodMeta of `forward`**"),
                gui.facts({k: v for k, v in _r["MethodMeta"].items()}),
                gui.facts(_r["facts"]),
            ]
        ),
        note="MethodMeta reports the planned sizes: 32 rows, the upper bound given at export, "
        "whatever batch you run.",
    )


@app.cell
def _(mo):
    max_batch = mo.ui.slider(2, 64, value=32, label="max batch at export", show_value=True)
    max_batch
    return (max_batch,)


@app.cell
def _(gui, max_batch, mo, topic):
    _r = gui.run(topic.dynamic_batch, max_batch=max_batch.value)
    gui.demo(
        topic.dynamic_batch,
        _r
        if not isinstance(_r, dict)
        else mo.vstack([gui.facts(_r["calls"]), gui.facts(_r["planned input"])]),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.verification, gui.facts(gui.run(topic.verification)))


@app.cell
def _(gui):
    lat_button = gui.run_button("Time eager and both .pte files")
    lat_button
    return (lat_button,)


@app.cell
def _(Unavailable, gui, lat_button, mo, topic, viz):
    def _latency():
        r = gui.run(topic.latency)
        if isinstance(r, Unavailable):
            return r
        return gui.figure(
            viz.eco_ao.per_row_lines(
                r["batches"], r["median ms"], xlabel="batch size", ylabel="median ms per call"
            )
        )

    gui.demo(
        topic.latency,
        _latency() if lat_button.value else mo.md("*Press the button to run this demo.*"),
        note="Reported only. The portable kernels grow fastest with the batch; XNNPACK stays "
        "close to eager PyTorch, which itself calls optimised CPU libraries.",
    )


@app.cell
def _(gui):
    child_button = gui.run_button("Load the .pte in a new process")
    child_button
    return (child_button,)


@app.cell
def _(child_button, gui, mo, topic):
    gui.demo(
        topic.fresh_process,
        gui.facts(gui.run(topic.fresh_process))
        if child_button.value
        else mo.md("*Press the button to run this demo.*"),
    )


if __name__ == "__main__":
    app.run()
