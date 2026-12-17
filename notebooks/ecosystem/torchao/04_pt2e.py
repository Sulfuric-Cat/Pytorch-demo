import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchao/04 · PT2E graph quantization",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchao import t04_pt2e as topic
    from torch_tour.env import Unavailable
    from torch_tour.tb import make_writer
    from torch_tour.training import history

    return Unavailable, gui, history, make_writer, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    calib = mo.ui.slider(1, 8, value=4, label="calibration batches", show_value=True)
    per_channel = mo.ui.switch(value=True, label="per-channel weights")
    share_relu = mo.ui.switch(value=True, label="ReLU shares the linear's scale")
    mo.hstack([calib, per_channel, share_relu], justify="start", gap=2)
    return calib, per_channel, share_relu


@app.cell
def _(calib, gui, mo, per_channel, share_relu, topic, viz):
    _r = gui.run(
        topic.custom_quantizer,
        calibration_batches=calib.value,
        per_channel=per_channel.value,
        share_relu=share_relu.value,
    )
    gui.demo(
        topic.custom_quantizer,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                mo.ui.tabs(
                    {
                        stage: mo.mermaid(viz.compiler.fx_mermaid(rows, direction="LR"))
                        for stage, rows in _r["rows"].items()
                    }
                ),
                gui.figure(
                    viz.compiler.stacked_counts(
                        _r["op counts"], title="nodes at each stage of the PT2E flow"
                    )
                ),
                mo.md("**Observers after calibration**"),
                gui.table(_r["observers"]),
                gui.facts(_r["facts"]),
            ]
        ),
        note="The tabs show the same graph three times. Observers (call_module boxes) appear "
        "on every edge the quantizer annotated; convert replaces each by a quantize/dequantize "
        "pair. With sharing on, the ReLU output reuses the linear's observer.",
    )


@app.cell
def _(mo):
    outlier = mo.ui.slider(1.0, 50.0, step=1.0, value=20.0, label="outlier factor", show_value=True)
    n_outliers = mo.ui.slider(0, 400, step=10, value=40, label="outliers", show_value=True)
    mo.hstack([outlier, n_outliers], justify="start", gap=2)
    return n_outliers, outlier


@app.cell
def _(gui, mo, n_outliers, outlier, topic, viz):
    _r = gui.run(topic.observers, outlier=outlier.value, outliers=n_outliers.value)
    gui.demo(
        topic.observers,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.figure(viz.eco_ao.observer_ranges(_r["values"], _r["ranges"])),
                gui.table(_r["rows"]),
            ]
        ),
        note="Per-tensor observers all stretch one range over the outliers. The per-channel "
        "observer gives the seven quiet channels their own small scales: compare the last "
        "column.",
    )


@app.cell
def _(gui, mo, topic, viz):
    _r = gui.run(topic.numeric_debugger)
    gui.demo(
        topic.numeric_debugger,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {row["node"]: min(row["SQNR dB"], 80.0) for row in _r["rows"]},
                        ylabel="SQNR dB (capped at 80)",
                        title="float versus X86 int8, node by node",
                        horizontal=True,
                    )
                ),
                gui.table(_r["rows"]),
            ]
        ),
        note="A node whose SQNR drops sharply compared with its input is where accuracy is "
        "lost; that is the layer to keep in float or to quantize more finely.",
    )


@app.cell
def _(gui):
    x86_button = gui.run_button("Quantize and compile for x86")
    x86_button
    return (x86_button,)


@app.cell
def _(Unavailable, gui, mo, topic, viz, x86_button):
    def _x86():
        r = gui.run(topic.x86_inductor)
        if isinstance(r, Unavailable):
            return r
        return mo.vstack(
            [
                gui.figure(
                    viz.compiler.grouped_bars(
                        {
                            label: {k: v for k, v in t.items() if k.endswith("ms")}
                            for label, t in r["timings"].items()
                        },
                        ylabel="ms per batch of 1024 (median)",
                        title="reported only: a shared CPU is noisy",
                    )
                ),
                gui.table([{"model": k} | v for k, v in r["timings"].items()]),
            ]
        )

    gui.demo(
        topic.x86_inductor,
        _x86() if x86_button.value else mo.md("*Press the button to run this demo.*"),
        note="In eager mode the q/dq graph is slower than float: it really quantizes and "
        "dequantizes around float matmuls. Compiled, inductor fuses each dq → linear → q into "
        "an int8 kernel.",
    )


@app.cell
def _(gui, mo):
    pq_steps = mo.ui.slider(10, 300, step=10, value=60, label="steps", show_value=True)
    pq_button = gui.run_button("Train with prepare_qat_pt2e")
    mo.hstack([pq_steps, pq_button], justify="start", gap=2)
    return pq_button, pq_steps


@app.cell
def _(gui, history, make_writer, mo, pq_button, pq_steps, topic, viz):
    def _qat():
        def render(records):
            cols = history(records)
            return gui.figure(
                viz.line_chart(
                    {"fake-quant accuracy": cols["fake-quant accuracy"]},
                    x=cols["step"],
                    ylabel="test accuracy",
                )
            )

        records = gui.live(
            topic.qat_pt2e(steps=pq_steps.value, writer=make_writer(topic.TOPIC.id)),
            render,
            every=10,
        )
        if not records:
            return mo.md("*No steps ran.*")
        return mo.vstack([render(records), gui.facts(records[-1].metrics)])

    gui.demo(
        topic.qat_pt2e,
        _qat() if pq_button.value else mo.md("*Press the button to run this demo.*"),
    )


if __name__ == "__main__":
    app.run()
