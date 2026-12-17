import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="torchao/06 · Prototype features")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchao import t06_prototype as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    mx_rows = mo.ui.dropdown({"64": 64, "128": 128, "256": 256}, value="128", label="out features")
    mx_cols = mo.ui.dropdown({"64": 64, "256": 256, "512": 512}, value="256", label="in features")
    mo.hstack([mx_rows, mx_cols], justify="start", gap=2)
    return mx_cols, mx_rows


@app.cell
def _(gui, mo, mx_cols, mx_rows, topic, viz):
    _r = gui.run(topic.microscaling, rows=mx_rows.value, cols=mx_cols.value)
    gui.demo(
        topic.microscaling,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_ao.scorecard(
                        [r for r in _r["rows"] if r["format"] != "bfloat16"],
                        metrics=(("bits per weight", "bits per weight"), ("SQNR dB", "SQNR dB")),
                        name_key="format",
                        title="microscaling formats on one bfloat16 Linear",
                    )
                ),
                gui.table(_r["rows"]),
                gui.facts({k: v for k, v in _r.items() if k != "rows"}),
            ]
        ),
        note="The extra quarter or half bit per weight is the shared block scale (more for "
        "small layers, whose scale tiles are padded). MXFP4 and "
        "NVFP4 pack two 4-bit values into each uint8 of `qdata`.",
    )


@app.cell
def _(mo):
    log_batch = mo.ui.slider(1, 64, value=8, label="batch", show_value=True)
    log_batch
    return (log_batch,)


@app.cell
def _(gui, log_batch, mo, topic):
    _r = gui.run(topic.logger_stats, batch=log_batch.value)
    gui.demo(
        topic.logger_stats,
        _r
        if not isinstance(_r, dict)
        else mo.vstack([gui.table(_r["rows"]), gui.facts(_r["facts"])]),
        note="`act` rows are the inputs of each linear, with the matmul shape M|K|N. The demo "
        "restores the default stdout logger afterwards, because the enable_* helpers redefine "
        "the operator for the whole process.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.low_precision_attention, gui.facts(gui.run(topic.low_precision_attention)))


@app.cell
def _(gui, topic):
    _r = gui.run(topic.uintx_configs)
    gui.demo(topic.uintx_configs, gui.table(_r["rows"]) if isinstance(_r, dict) else _r)


@app.cell
def _(gui):
    uintx_button = gui.run_button("Quantize with UIntx on the GPU")
    uintx_button
    return (uintx_button,)


@app.cell
def _(gui, mo, topic, uintx_button):
    gui.demo(
        topic.uintx_on_gpu,
        gui.facts(gui.run(topic.uintx_on_gpu))
        if uintx_button.value
        else mo.md("*Press the button to run this demo.*"),
    )


if __name__ == "__main__":
    app.run()
