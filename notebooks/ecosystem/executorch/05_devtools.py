import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="executorch/05 · Developer tools")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.executorch import t05_devtools as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.etrecord)
    gui.demo(
        topic.etrecord,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.facts(_r["facts"]),
                mo.accordion(
                    {"The edge graph kept in the ETRecord": mo.plain_text(_r["edge graph"])}
                ),
            ]
        ),
    )


@app.cell
def _(mo):
    runs = mo.ui.slider(1, 20, value=5, label="runs", show_value=True)
    delegated = mo.ui.switch(value=False, label="lower to XNNPACK")
    mo.hstack([runs, delegated], justify="start", gap=2)
    return delegated, runs


@app.cell
def _(delegated, gui, mo, runs, topic, viz):
    _r = gui.run(topic.profile, runs=runs.value, delegated=delegated.value)
    gui.demo(
        topic.profile,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.figure(viz.eco_ao.event_timeline(_r["timeline"])),
                gui.table(_r["rows"]),
                gui.facts(_r["facts"]),
                mo.accordion({"print_data_tabular()": mo.plain_text(_r["print_data_tabular"])}),
            ]
        ),
        note="Each bar is one operator call in one run; the first run is usually the slowest "
        "(cold caches). With XNNPACK on, the delegate's own operators appear as events too, "
        "marked delegated.",
    )


@app.cell
def _(mo):
    distance = mo.ui.dropdown(["MSE", "L1", "SNR"], value="MSE", label="distance")
    distance
    return (distance,)


@app.cell
def _(distance, gui, topic):
    _r = gui.run(topic.numeric_gap, distance=distance.value)
    gui.demo(
        topic.numeric_gap,
        _r if not isinstance(_r, dict) else gui.table(_r["rows"]),
        note="Each row pairs an operator of the exported graph with the runtime kernel that "
        "computed it. For a float model on the portable kernels the gaps are at rounding "
        "level; a quantized or delegated model is where this table earns its keep.",
    )


@app.cell
def _(mo):
    tamper = mo.ui.switch(value=False, label="put a wrong expectation in case 1")
    tamper
    return (tamper,)


@app.cell
def _(gui, mo, tamper, topic):
    _r = gui.run(topic.bundled_program, tamper=tamper.value)
    gui.demo(
        topic.bundled_program,
        _r
        if not isinstance(_r, dict)
        else mo.vstack([gui.facts(_r["facts"]), gui.facts(_r["verification"])]),
    )


if __name__ == "__main__":
    app.run()
