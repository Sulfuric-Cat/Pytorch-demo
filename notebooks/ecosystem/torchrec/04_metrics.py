import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="torchrec/04 · Metrics")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchrec import t04_metrics as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    ms_batches = mo.ui.slider(10, 80, value=40, label="batches", show_value=True)
    ms_window = mo.ui.slider(100, 2000, step=100, value=500, label="window_size", show_value=True)
    ms_drift_at = mo.ui.slider(1, 79, value=20, label="drift starts at batch", show_value=True)
    ms_drift = mo.ui.slider(
        0.25, 4.0, step=0.25, value=3.0, label="odds multiplier", show_value=True
    )
    mo.hstack([ms_batches, ms_window, ms_drift_at, ms_drift], justify="start", gap=2)
    return ms_batches, ms_drift, ms_drift_at, ms_window


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    ms_batches,
    ms_drift,
    ms_drift_at,
    ms_window,
    topic,
    viz,
):
    _r = gui.run(
        topic.metric_stream,
        batches=ms_batches.value,
        window_size=ms_window.value,
        drift_at=ms_drift_at.value,
        drift=ms_drift.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_rec.window_vs_lifetime(
                        _r["series"],
                        ("ne", "calibration", "ctr", "auc", "accuracy", "mse"),
                        _r["drift_at"],
                        columns=3,
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.metric_stream,
        _out,
        note="Batches of 100. After the drift the true odds of a click are multiplied while the predictions stay the same: calibration and CTR move at once in the window and slowly over the lifetime. AUC hardly moves, because multiplying everyone's odds keeps the ranking: a ranking metric cannot see a calibration problem, which is why NE and calibration are monitored next to it.",
    )


@app.cell
def _(mo):
    mg_samples = mo.ui.slider(200, 10000, step=200, value=2000, label="samples", show_value=True)
    mg_weighted = mo.ui.switch(value=False, label="random weights")
    mo.hstack([mg_samples, mg_weighted], justify="start", gap=2)
    return mg_samples, mg_weighted


@app.cell
def _(Unavailable, gui, mg_samples, mg_weighted, mo, topic):
    _r = gui.run(topic.metric_gallery, samples=mg_samples.value, weighted=mg_weighted.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack([gui.facts(_r["facts"]), gui.table(_r["rows"], page_size=40)])
    )
    gui.demo(
        topic.metric_gallery,
        _out,
        note="Labels are drawn from the predictions, so the model is calibrated (calibration near 1). An empty formula cell means the value is shown but not recomputed here. With weights on, every weighted metric still matches its weighted formula, and unweighted_ne ignores the weights by design.",
    )


@app.cell
def _(mo):
    nd_sessions = mo.ui.slider(1, 20, value=6, label="sessions", show_value=True)
    nd_size = mo.ui.slider(2, 20, value=8, label="items per session", show_value=True)
    nd_noise = mo.ui.slider(
        0.0, 3.0, step=0.1, value=0.5, label="prediction noise", show_value=True
    )
    nd_exp = mo.ui.switch(value=False, label="exponential_gain")
    mo.hstack([nd_sessions, nd_size, nd_noise, nd_exp], justify="start", gap=2)
    return nd_exp, nd_noise, nd_sessions, nd_size


@app.cell
def _(gui, nd_exp, nd_noise, nd_sessions, nd_size, topic):
    gui.demo(
        topic.ndcg_sessions,
        gui.facts(
            gui.run(
                topic.ndcg_sessions,
                sessions=nd_sessions.value,
                per_session=nd_size.value,
                noise=nd_noise.value,
                exponential_gain=nd_exp.value,
            )
        ),
        note="More noise in the predictions shuffles each session's ranking and the reported 1 - NDCG rises. With exponential gain a relevance of 2 counts 3 instead of 2.",
    )


@app.cell
def _(mo):
    mt_weight = mo.ui.slider(
        1.0, 50.0, step=1.0, value=10.0, label="negative down-sampling factor", show_value=True
    )
    mt_weight
    return (mt_weight,)


@app.cell
def _(Unavailable, gui, mo, mt_weight, topic):
    _r = gui.run(topic.multi_task, weight_negatives=mt_weight.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack([gui.facts(_r["facts"]), gui.facts(_r["values"])])
    )
    gui.demo(
        topic.multi_task,
        _out,
        note="Down-sampling negatives makes the kept data look like a click rate near 0.8; weighting each kept negative by the factor brings the reported CTR back to the true rate.",
    )


if __name__ == "__main__":
    app.run()
