import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="captum/04 · Layer and neuron attribution",
)


@app.cell
def _():
    import marimo as mo
    import torch

    from torch_tour import gui, viz
    from torch_tour.ecosystem.captum import t04_layer_neuron as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, torch, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo, topic):
    lg_index = mo.ui.slider(0, 63, value=0, label="validation image", show_value=True)
    lg_layer = mo.ui.dropdown(topic.LAYERS, value="conv2", label="layer")
    mo.hstack([lg_index, lg_layer], justify="start", gap=2)
    return lg_index, lg_layer


@app.cell
def _(Unavailable, gui, lg_index, lg_layer, mo, topic, torch, viz):
    _l = gui.run(topic.layer_gallery, index=lg_index.value, layer=lg_layer.value)
    if isinstance(_l, Unavailable):
        _out = _l
    else:
        _channels = _l["per channel (summed over positions)"]
        # Each row scaled to its largest absolute value (Grad-CAM, with a
        # single channel, is not in this dict).
        _rows = _channels
        _scaled = torch.stack([v / v.abs().max().clamp(min=1e-12) for v in _rows.values()])
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.attribution_maps(
                        _l["spatial (summed over channels)"], image=_l["image"], columns=7
                    )
                ),
                gui.figure(
                    viz.eco_interpret.matrix(
                        _scaled,
                        list(_rows),
                        [f"ch {i}" for i in range(_scaled.shape[1])],
                        title="per channel, scaled per method",
                    )
                ),
                gui.table(_l["rows"]),
            ]
        )
    gui.demo(
        topic.layer_gallery,
        _out,
        note=(
            "LayerActivation is not an attribution (no target); everything else explains the "
            "class score. Conductance, layer IG and layer DeepLift all total F(x) - F(0)."
        ),
    )


@app.cell
def _(mo, topic):
    gc_index = mo.ui.slider(0, 63, value=0, label="validation image", show_value=True)
    gc_layer = mo.ui.dropdown(topic.LAYERS, value="conv2", label="layer")
    gc_relu = mo.ui.switch(value=True, label="relu_attributions")
    gc_mode = mo.ui.dropdown(
        ["bilinear", "nearest", "bicubic", "area"], value="bilinear", label="interpolate_mode"
    )
    mo.hstack([gc_index, gc_layer, gc_relu, gc_mode], justify="start", gap=2)
    return gc_index, gc_layer, gc_mode, gc_relu


@app.cell
def _(Unavailable, gc_index, gc_layer, gc_mode, gc_relu, gui, mo, topic, viz):
    _g = gui.run(
        topic.grad_cam,
        index=gc_index.value,
        layer=gc_layer.value,
        relu=gc_relu.value,
        mode=gc_mode.value,
    )
    if isinstance(_g, Unavailable):
        _out = _g
    else:
        _maps = {f"{k} (coarse)": v for k, v in _g["coarse"].items()}
        _maps.update({f"{k} (upsampled)": v for k, v in _g["upsampled"].items()})
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.attribution_maps(
                        _maps, image=_g["image"], columns=4, shared_scale=True
                    )
                ),
                gui.facts(
                    {k: v for k, v in _g.items() if k not in ("image", "coarse", "upsampled")}
                ),
            ]
        )
    gui.demo(
        topic.grad_cam,
        _out,
        note=(
            "One shared scale: the predicted class has by far the strongest map. Switch "
            "relu_attributions off to see the evidence against the other classes."
        ),
    )


@app.cell
def _(gui, mo, topic):
    _c = gui.run(topic.layer_completeness)
    gui.demo(
        topic.layer_completeness,
        _c
        if not isinstance(_c, dict)
        else mo.vstack(
            [gui.table(_c["rows"]), gui.facts({k: v for k, v in _c.items() if k != "rows"})]
        ),
        note="Every total matches F(x) - F(baseline) up to its convergence delta.",
    )


@app.cell
def _(mo):
    ng_index = mo.ui.slider(0, 63, value=0, label="validation image", show_value=True)
    ng_channel = mo.ui.slider(0, 7, value=0, label="conv2 channel", show_value=True)
    ng_row = mo.ui.slider(0, 7, value=3, label="row", show_value=True)
    ng_col = mo.ui.slider(0, 7, value=3, label="column", show_value=True)
    mo.hstack([ng_index, ng_channel, ng_row, ng_col], justify="start", gap=2)
    return ng_channel, ng_col, ng_index, ng_row


@app.cell
def _(Unavailable, gui, mo, ng_channel, ng_col, ng_index, ng_row, topic, viz):
    _n = gui.run(
        topic.neuron_gallery,
        index=ng_index.value,
        channel=ng_channel.value,
        row=ng_row.value,
        col=ng_col.value,
    )
    if isinstance(_n, Unavailable):
        _out = _n
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.attribution_maps(
                        {"channel activation": _n["channel activation map"], **_n["maps"]},
                        image=_n["image"],
                        columns=6,
                    )
                ),
                gui.table(_n["rows"]),
                gui.facts(
                    {
                        k: v
                        for k, v in _n.items()
                        if k not in ("image", "maps", "rows", "channel activation map")
                    }
                ),
            ]
        )
    gui.demo(
        topic.neuron_gallery,
        _out,
        note=(
            "Move the row and column: the nonzero square (the receptive field) follows. "
            "The last panel explains the whole channel instead of one position."
        ),
    )


if __name__ == "__main__":
    app.run()
