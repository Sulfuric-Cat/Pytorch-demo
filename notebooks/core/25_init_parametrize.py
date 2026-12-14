import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/25 · Initialization, parametrization and pruning",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t25_init_parametrize as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    ig_fan = mo.ui.slider(
        16, 256, step=16, value=64, label="matrix size (fan_in = fan_out)", show_value=True
    )
    ig_fan
    return (ig_fan,)


@app.cell
def _(Unavailable, gui, ig_fan, mo, topic, viz):
    _r = gui.run(topic.init_gallery, fan=ig_fan.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.table(_r["table"]),
                gui.figure(
                    viz.nn.matrix_grid(
                        _r["samples"], columns=5, diverging=True, annotate=False, cell=0.2
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.init_gallery,
        _out,
        note="The table compares each measured standard deviation with what the scheme promises. The heatmaps show the top-left 12 x 12 corner of each matrix (red positive, blue negative, each on its own scale).",
    )


@app.cell
def _(mo, topic):
    ds_init = mo.ui.dropdown(list(topic.INITS), value="default (PyTorch)", label="initialization")
    ds_act = mo.ui.dropdown(list(topic.ACTIVATIONS), value="tanh", label="activation")
    ds_depth = mo.ui.slider(5, 50, step=5, value=20, label="layers", show_value=True)
    mo.hstack([ds_init, ds_act, ds_depth], justify="start", gap=2)
    return ds_act, ds_depth, ds_init


@app.cell
def _(Unavailable, ds_act, ds_depth, ds_init, gui, mo, topic, viz):
    _r = gui.run(
        topic.deep_signal, init=ds_init.value, activation=ds_act.value, depth=ds_depth.value
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.bars_by_layer(
                        {
                            "std of activations": _r["std of activations"],
                            "std of gradients": _r["std of gradients"],
                        },
                        _r["layers"],
                        logy=True,
                        title=f"{ds_init.value}, {ds_act.value}",
                    )
                ),
                gui.facts(
                    {
                        _n: _v
                        for _n, _v in _r.items()
                        if _n not in ("layers", "std of activations", "std of gradients")
                    }
                ),
            ]
        )
    )
    gui.demo(
        topic.deep_signal,
        _out,
        note="Log scale. A straight falling line is a vanishing signal, a rising one an exploding signal; with a matched init (Kaiming for relu, Xavier or orthogonal with gain for tanh) both lines stay flat.",
    )


@app.cell
def _(mo):
    grid_depth = mo.ui.slider(5, 50, step=5, value=20, label="layers", show_value=True)
    grid_depth
    return (grid_depth,)


@app.cell
def _(Unavailable, gui, grid_depth, topic, viz):
    _r = gui.run(topic.init_activation_grid, depth=grid_depth.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else gui.figure(
            viz.nn.labeled_heatmap(
                _r["log10 std"],
                _r["rows"],
                _r["columns"],
                title=f"std of the activations after {grid_depth.value} layers",
                colorbar_label="log10(std)",
                diverging=True,
                annotations=[[f"{_v:.1e}" for _v in _row] for _row in _r["std"].tolist()],
            )
        )
    )
    gui.demo(
        topic.init_activation_grid,
        _out,
        note="White cells (log10 near 0) kept a unit-scale signal; blue ones vanished, red ones exploded.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.default_inits,
        gui.facts(gui.run(topic.default_inits)),
        note="The default is a uniform distribution whose bound depends only on fan_in, not on the activation that follows.",
    )


@app.cell
def _(mo):
    cp_steps = mo.ui.slider(0, 100, step=10, value=20, label="SGD steps", show_value=True)
    cp_leave = mo.ui.switch(value=True, label="leave_parametrized")
    mo.hstack([cp_steps, cp_leave], justify="start", gap=2)
    return cp_leave, cp_steps


@app.cell
def _(Unavailable, cp_leave, cp_steps, gui, mo, topic, viz):
    _r = gui.run(
        topic.custom_parametrization, steps=cp_steps.value, leave_parametrized=cp_leave.value
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.matrix_grid(
                        {
                            "layer.weight (symmetric x 2)": _r["weight"],
                            "parametrizations.weight.original": _r["original"],
                        },
                        diverging=True,
                        cell=0.6,
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.custom_parametrization,
        _out,
        note="Left: the weight the layer uses, mirrored across the diagonal. Right: the tensor that is actually stored and trained (after `layer.weight = I`, the right inverses store eye/2 in the upper triangle).",
    )


@app.cell
def _(mo):
    bp_kind = mo.ui.dropdown(
        ["orthogonal", "spectral_norm", "weight_norm"], value="orthogonal", label="parametrization"
    )
    bp_steps = mo.ui.slider(10, 200, step=10, value=30, label="Adam steps", show_value=True)
    mo.hstack([bp_kind, bp_steps], justify="start", gap=2)
    return bp_kind, bp_steps


@app.cell
def _(Unavailable, bp_kind, bp_steps, gui, mo, topic, viz):
    _r = gui.run(topic.builtin_parametrizations, kind=bp_kind.value, steps=bp_steps.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.curve_grid(
                        {
                            "largest singular value of the weight": {
                                "": _r["largest singular value per step"]
                            },
                            "training loss": {"": _r["loss"]},
                        },
                        list(range(1, bp_steps.value + 1)),
                        columns=2,
                        xlabel="step",
                        zero_lines=False,
                        panel_size=(4.0, 2.6),
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.builtin_parametrizations,
        _out,
        note="The target is 3x a random matrix, which an orthogonal or spectrally normalized layer cannot reach: the constraint wins and the loss stays high. weight_norm leaves the scale free.",
    )


@app.cell
def _(mo):
    pm_amount = mo.ui.slider(0.1, 0.9, step=0.1, value=0.5, label="amount", show_value=True)
    pm_amount
    return (pm_amount,)


@app.cell
def _(Unavailable, gui, mo, pm_amount, topic, viz):
    _r = gui.run(topic.pruning_methods, amount=pm_amount.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.nn.image_panels(
                        _r["masks"], columns=4, panel=2.6, value_range=(0.0, 1.0), cmap="Greys"
                    )
                ),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.pruning_methods,
        _out,
        note="Masks of an 8 x 12 weight: black = kept, white = pruned. Structured methods remove whole rows (output neurons) or columns (inputs).",
    )


@app.cell
def _(gui):
    pa_button = gui.run_button("Train and prune")
    pa_button
    return (pa_button,)


@app.cell
def _(Unavailable, gui, mo, pa_button, topic, viz):
    def _sweep():
        _r = gui.run(topic.prune_accuracy)
        if isinstance(_r, Unavailable):
            return _r
        return gui.figure(
            viz.line_chart(
                _r["accuracy"] | {"chance": [_r["chance"]] * len(_r["sparsity"])},
                x=_r["sparsity"],
                xlabel="fraction of weights pruned",
                ylabel="accuracy",
            )
        )

    gui.demo(
        topic.prune_accuracy,
        _sweep() if pa_button.value else mo.md("*Press **Train and prune** to run this demo.*"),
        note="Same trained model each time, pruned without fine-tuning. In practice pruning is followed by a few epochs of training to recover.",
    )


@app.cell
def _(mo):
    gc_norm = mo.ui.slider(0.1, 10.0, step=0.1, value=1.0, label="max_norm", show_value=True)
    gc_value = mo.ui.slider(0.01, 1.0, step=0.01, value=0.05, label="clip_value", show_value=True)
    mo.hstack([gc_norm, gc_value], justify="start", gap=2)
    return gc_norm, gc_value


@app.cell
def _(Unavailable, gc_norm, gc_value, gui, mo, topic, viz):
    _r = gui.run(topic.gradient_clipping, max_norm=gc_norm.value, clip_value=gc_value.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.nn.grouped_bars(_r["norms"], ylabel="gradient norm per parameter")),
                gui.facts(_r["facts"]),
            ]
        )
    )
    gui.demo(
        topic.gradient_clipping,
        _out,
        note="Norm clipping scales every bar by the same factor; value clipping hits the parameters with the largest entries hardest and so turns the gradient.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.bn_fusion,
        gui.facts(gui.run(topic.bn_fusion)),
        note="Exactly the same outputs with one layer instead of two, which is why inference exporters fold batch norm.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.parameter_utilities,
        gui.facts(gui.run(topic.parameter_utilities)),
        note="channels_last reorders the weight's strides (channel becomes the fastest axis) without changing its shape.",
    )


if __name__ == "__main__":
    app.run()
