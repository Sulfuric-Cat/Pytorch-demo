import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="opacus/04 · Validation, DP layers and memory",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.opacus import t04_validation_layers as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(Unavailable, gui, mo, topic):
    _v = gui.run(topic.validate_and_fix)
    gui.demo(
        topic.validate_and_fix,
        _v
        if isinstance(_v, Unavailable)
        else mo.vstack(
            [gui.table(_v["errors"]), gui.facts({k: v for k, v in _v.items() if k != "errors"})]
        ),
        note="The error messages explain the reason; fix applies the recommended replacement.",
    )


@app.cell
def _(mo):
    dl_len = mo.ui.slider(2, 20, value=6, label="sequence length", show_value=True)
    dl_batch = mo.ui.slider(2, 8, value=4, label="batch", show_value=True)
    mo.hstack([dl_len, dl_batch], justify="start", gap=2)
    return dl_batch, dl_len


@app.cell
def _(Unavailable, dl_batch, dl_len, gui, mo, topic):
    _d = gui.run(topic.dp_layers, seq_len=dl_len.value, batch=dl_batch.value)
    gui.demo(
        topic.dp_layers,
        _d
        if isinstance(_d, Unavailable)
        else mo.vstack(
            [gui.table(_d["rows"]), gui.facts({k: v for k, v in _d.items() if k != "rows"})]
        ),
        note=(
            "All differences are float rounding, except DPMultiheadAttention with "
            "batch_first=True: same attention weights, different output (an Opacus 1.6.0 bug)."
        ),
    )


@app.cell
def _(mo):
    pb_rate = mo.ui.dropdown([0.002, 0.01, 0.05, 0.1], value=0.01, label="sample rate")
    pb_rate
    return (pb_rate,)


@app.cell
def _(Unavailable, gui, mo, pb_rate, topic, viz):
    _p = gui.run(topic.poisson_batches, sample_rate=pb_rate.value)
    if isinstance(_p, Unavailable):
        _out = _p
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.histogram(
                        {
                            "DPDataLoader": _p["DPDataLoader batch sizes"],
                            "UniformWithReplacementSampler": _p["sampler batch sizes"],
                        },
                        bins=20,
                        xlabel="batch size",
                        vlines={"N q": _p["expected mean (N q)"]},
                    )
                ),
                gui.facts(
                    {
                        k: v
                        for k, v in _p.items()
                        if k not in ("DPDataLoader batch sizes", "sampler batch sizes")
                    }
                ),
            ]
        )
    gui.demo(
        topic.poisson_batches,
        _out,
        note="At a small sample rate an empty batch becomes possible: Opacus handles it.",
    )


@app.cell
def _(mo):
    mm_logical = mo.ui.slider(50, 500, step=50, value=200, label="logical batch", show_value=True)
    mm_physical = mo.ui.slider(
        8, 128, step=8, value=64, label="max physical batch", show_value=True
    )
    mo.hstack([mm_logical, mm_physical], justify="start", gap=2)
    return mm_logical, mm_physical


@app.cell
def _(Unavailable, gui, mm_logical, mm_physical, mo, topic, viz):
    _m = gui.run(
        topic.memory_manager, logical_batch=mm_logical.value, max_physical=mm_physical.value
    )
    if isinstance(_m, Unavailable):
        _out = _m
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {str(i + 1): s for i, s in enumerate(_m["physical batch sizes"])},
                        ylabel="examples",
                        title="physical batches in order",
                    )
                ),
                gui.facts({k: v for k, v in _m.items() if k != "physical batch sizes"}),
            ]
        )
    gui.demo(
        topic.memory_manager,
        _out,
        note="Many physical batches, but the accountant counts one step per logical batch.",
    )


if __name__ == "__main__":
    app.run()
