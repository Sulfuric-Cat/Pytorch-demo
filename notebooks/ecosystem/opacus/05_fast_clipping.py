import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="opacus/05 · Fast gradient clipping and distributed DP",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.opacus import t05_fast_clipping as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    gc_batch = mo.ui.slider(8, 256, step=8, value=64, label="batch", show_value=True)
    gc_width = mo.ui.dropdown([32, 128, 256, 512], value=256, label="hidden width")
    mo.hstack([gc_batch, gc_width], justify="start", gap=2)
    return gc_batch, gc_width


@app.cell
def _(Unavailable, gc_batch, gc_width, gui, mo, topic, viz):
    _g = gui.run(topic.ghost_clipping, batch=gc_batch.value, width=gc_width.value)
    if isinstance(_g, Unavailable):
        _out = _g
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {
                            r["path"].replace("GradSampleModule", "GSM"): max(
                                r["per-sample state held (bytes)"], 1
                            )
                            for r in _g["rows"]
                        },
                        ylabel="bytes held after backward",
                        logy=True,
                        horizontal=True,
                    )
                ),
                gui.table(_g["rows"]),
                gui.facts({k: v for k, v in _g.items() if k != "rows"}),
            ]
        )
    gui.demo(
        topic.ghost_clipping,
        _out,
        note=(
            "Same gradient to float precision; the standard path holds batch x parameters "
            "floats, the fast paths one norm per example and parameter."
        ),
    )


@app.cell
def _(gui):
    ge_button = gui.run_button("Train with ghost clipping")
    ge_button
    return (ge_button,)


@app.cell
def _(ge_button, gui, mo, topic):
    gui.demo(
        topic.ghost_with_engine,
        gui.facts(gui.run(topic.ghost_with_engine))
        if ge_button.value
        else mo.md("*Press the button to run this demo.*"),
    )


@app.cell
def _(gui, mo, topic):
    dd_clipping = mo.ui.dropdown(topic.CLIPPING, value="flat", label="clipping")
    dd_steps = mo.ui.slider(2, 40, value=10, label="steps", show_value=True)
    dd_button = gui.run_button("Launch two processes")
    mo.hstack([dd_clipping, dd_steps, dd_button], justify="start", gap=2)
    return dd_button, dd_clipping, dd_steps


@app.cell
def _(Unavailable, dd_button, dd_clipping, dd_steps, gui, mo, topic, viz):
    if dd_button.value:
        _d = gui.run(topic.distributed_dp, clipping=dd_clipping.value, steps=dd_steps.value)
        if isinstance(_d, Unavailable):
            _out = _d
        else:
            _sizes = _d["local batch sizes"]
            _out = mo.vstack(
                [
                    gui.table(_d["rows"]),
                    gui.figure(
                        viz.eco_interpret.multi_line(
                            {f"rank {r}": s for r, s in _sizes.items()},
                            x=list(range(1, len(_sizes[0]) + 1)),
                            xlabel="step",
                            ylabel="local batch size",
                        )
                    ),
                    gui.facts(
                        {k: v for k, v in _d.items() if k not in ("rows", "local batch sizes")}
                    ),
                ]
            )
    else:
        _out = mo.md("*Press the button to start two worker processes (a few seconds).*")
    gui.demo(
        topic.distributed_dp,
        _out,
        note=(
            "Rank 1 starts from different weights; after DPDDP both hold rank 0's, and after "
            "training both still hold the same."
        ),
    )


if __name__ == "__main__":
    app.run()
