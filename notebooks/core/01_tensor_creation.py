import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/01 · Tensor creation, dtypes and devices",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t01_tensor_creation as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    n = mo.ui.slider(2, 8, value=5, label="n", show_value=True)
    seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([n, seed], justify="start", gap=2)
    return n, seed


@app.cell
def _(gui, n, seed, topic, viz):
    _result = gui.run(topic.creation_gallery, n=n.value, seed=seed.value)
    gui.demo(
        topic.creation_gallery,
        gui.figure(viz.heatmap_grid(_result, columns=3)),
        note="Each panel is one tensor; brighter cells hold larger values. Move `n` or change the seed.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.copy_or_share,
        gui.table(gui.run(topic.copy_or_share)),
        note="The source is changed after the tensor is built. If the tensor changes too, they share memory.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.dtype_table, gui.table(gui.run(topic.dtype_table)))


@app.cell
def _(gui, mo, topic, viz):
    _p = gui.run(topic.promotion_matrix)
    gui.demo(
        topic.promotion_matrix,
        mo.vstack(
            [
                gui.figure(
                    viz.category_matrix(
                        _p["matrix"], _p["names"], _p["names"], title="result dtype of row ⊕ column"
                    )
                ),
                mo.md("**With Python scalars**"),
                gui.facts(_p["scalars"]),
                mo.md("**torch.can_cast**"),
                gui.facts(_p["casts"]),
            ]
        ),
        note="Same color means same result dtype. Note the one surprise in the integer block: `uint8` with `int8` gives `int16`.",
    )


@app.cell
def _(mo):
    value = mo.ui.dropdown(
        {
            "2**24 + 1 (first integer float32 cannot hold)": 16777217.0,
            "0.1": 0.1,
            "300 (overflows int8)": 300.0,
            "70000 (overflows float16)": 70000.0,
            "1e-8": 1e-8,
        },
        value="2**24 + 1 (first integer float32 cannot hold)",
        label="value to store",
    )
    value
    return (value,)


@app.cell
def _(gui, topic, value):
    gui.demo(topic.precision_loss, gui.table(gui.run(topic.precision_loss, value=value.value)))


@app.cell
def _(gui, topic):
    gui.demo(topic.default_dtype, gui.facts(gui.run(topic.default_dtype)))


@app.cell
def _(mo):
    rows = mo.ui.slider(1, 6, value=3, label="rows", show_value=True)
    cols = mo.ui.slider(1, 6, value=4, label="cols", show_value=True)
    mo.hstack([rows, cols], justify="start", gap=2)
    return cols, rows


@app.cell
def _(cols, gui, rows, topic):
    gui.demo(
        topic.tensor_attributes,
        gui.facts(gui.run(topic.tensor_attributes, rows=rows.value, cols=cols.value)),
    )


@app.cell
def _(gui, mo, topic):
    gui.demo(
        topic.device_report,
        mo.vstack(
            [
                gui.facts(gui.run(topic.device_report)),
                mo.accordion({"Everything this machine offers": gui.environment()}),
            ]
        ),
    )


@app.cell
def _(gui, mo):
    from torch_tour.env import available_devices

    megabytes = mo.ui.slider(1, 256, value=16, label="megabytes", show_value=True)
    device = mo.ui.dropdown(["auto", *available_devices()], value="auto", label="device")
    # Copying a few hundred megabytes can take a moment, so this demo waits for the button.
    roundtrip_button = gui.run_button("Time the round trip")
    mo.hstack([megabytes, device, roundtrip_button], justify="start", gap=2)
    return device, megabytes, roundtrip_button


@app.cell
def _(device, gui, megabytes, mo, roundtrip_button, topic):
    _out = (
        gui.facts(gui.run(topic.device_roundtrip, megabytes=megabytes.value, device=device.value))
        if roundtrip_button.value
        else mo.md("*Press the button to run this demo.*")
    )
    gui.demo(topic.device_roundtrip, _out)


@app.cell
def _(mo):
    batch = mo.ui.slider(1, 64, value=8, label="batch", show_value=True)
    size = mo.ui.slider(32, 512, step=32, value=224, label="image size", show_value=True)
    mo.hstack([batch, size], justify="start", gap=2)
    return batch, size


@app.cell
def _(batch, gui, mo, size, topic):
    _m = gui.run(topic.meta_shapes, batch=batch.value, size=size.value)
    gui.demo(
        topic.meta_shapes,
        mo.vstack(
            [
                gui.facts({k: v for k, v in _m.items() if k != "layer outputs"}),
                mo.md("**Output shape after each layer**"),
                gui.facts(_m["layer outputs"]),
            ]
        ),
        note="No memory is allocated for the input or the weights, whatever the sliders say.",
    )


@app.cell
def _(mo):
    precision = mo.ui.slider(0, 8, value=2, label="precision", show_value=True)
    edgeitems = mo.ui.slider(1, 5, value=2, label="edgeitems", show_value=True)
    sci_mode = mo.ui.switch(value=False, label="sci_mode")
    mo.hstack([precision, edgeitems, sci_mode], justify="start", gap=2)
    return edgeitems, precision, sci_mode


@app.cell
def _(edgeitems, gui, mo, precision, sci_mode, topic):
    _o = gui.run(
        topic.print_options,
        precision=precision.value,
        sci_mode=sci_mode.value,
        edgeitems=edgeitems.value,
    )
    gui.demo(
        topic.print_options,
        mo.vstack([mo.vstack([mo.md(f"**{_k}**"), mo.plain_text(_v)]) for _k, _v in _o.items()]),
    )


@app.cell
def _(mo):
    fill_value = mo.ui.slider(-3.0, 3.0, step=0.5, value=2.5, label="fill value", show_value=True)
    fill_value
    return (fill_value,)


@app.cell
def _(fill_value, gui, topic):
    gui.demo(
        topic.more_constructors,
        gui.facts(gui.run(topic.more_constructors, fill=fill_value.value)),
        note="Try a fraction: the integer tensor keeps its dtype and truncates the fill value.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.predicates, gui.table(gui.run(topic.predicates)))


if __name__ == "__main__":
    app.run()
