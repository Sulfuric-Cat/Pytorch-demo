import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="torchao/03 · Sparsity")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchao import t03_sparsity as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    tf_rows = mo.ui.slider(2, 16, value=8, label="rows", show_value=True)
    tf_cols = mo.ui.slider(8, 64, step=4, value=32, label="columns", show_value=True)
    mo.hstack([tf_rows, tf_cols], justify="start", gap=2)
    return tf_cols, tf_rows


@app.cell
def _(gui, mo, tf_cols, tf_rows, topic, viz):
    _r = gui.run(topic.two_to_four, rows=tf_rows.value, cols=tf_cols.value)
    gui.demo(
        topic.two_to_four,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_ao.tensor_panels(
                        {"weight before": _r["before"], "after": _r["after"], "mask": _r["mask"]},
                        columns=3,
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        ),
        note="Read the mask in runs of four columns: each run has exactly two kept cells. That "
        "regularity is what lets the hardware store half the values plus 2-bit indices.",
    )


@app.cell
def _(mo):
    loud = mo.ui.slider(0, 16, value=4, label="loud input channels", show_value=True)
    loudness = mo.ui.slider(1.0, 20.0, step=1.0, value=8.0, label="loudness", show_value=True)
    mo.hstack([loud, loudness], justify="start", gap=2)
    return loud, loudness


@app.cell
def _(gui, loud, loudness, mo, topic, viz):
    _r = gui.run(topic.wanda_versus_magnitude, loud_channels=loud.value, loudness=loudness.value)
    gui.demo(
        topic.wanda_versus_magnitude,
        _r
        if not isinstance(_r, dict)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_ao.pruning_masks(
                        _r["channel norms"],
                        {"magnitude": _r["magnitude mask"], "Wanda": _r["wanda mask"]},
                        loud=loud.value,
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        ),
        note="Red bars are the loud channels. Wanda keeps their columns almost whole and "
        "prunes the quiet ones harder, which roughly halves the output error here.",
    )


@app.cell
def _(gui):
    sweep_button = gui.run_button("Prune the classifier at every level")
    sweep_button
    return (sweep_button,)


@app.cell
def _(Unavailable, gui, mo, sweep_button, topic, viz):
    def _sweep():
        r = gui.run(topic.accuracy_vs_sparsity)
        if isinstance(r, Unavailable):
            return r
        return mo.vstack(
            [
                gui.figure(viz.eco_ao.sparsity_curves(r["levels"], r["curves"], r["2:4"])),
                gui.facts(r["2:4"]),
            ]
        )

    gui.demo(
        topic.accuracy_vs_sparsity,
        _sweep() if sweep_button.value else mo.md("*Press the button to run this demo.*"),
        note="No fine-tuning after pruning, so the drop is the raw cost. In practice pruning "
        "is followed by a short retraining that recovers much of it.",
    )


@app.cell
def _(gui):
    speed_button = gui.run_button("Time dense against 2:4 sparse")
    speed_button
    return (speed_button,)


@app.cell
def _(gui, mo, speed_button, topic):
    gui.demo(
        topic.semi_structured_speed,
        gui.facts(gui.run(topic.semi_structured_speed))
        if speed_button.value
        else mo.md("*Press the button to run this demo.*"),
        note="On a CPU this is skipped: torch's semi-structured sparse tensor only exists for "
        "CUDA (the first demo shows the error it raises).",
    )


if __name__ == "__main__":
    app.run()
