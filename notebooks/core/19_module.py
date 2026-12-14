import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/19 · Module anatomy, containers and hooks",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t19_module as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    features = mo.ui.slider(1, 6, value=3, label="features", show_value=True)
    features
    return (features,)


@app.cell
def _(features, gui, topic):
    gui.demo(
        topic.parameters_and_buffers,
        gui.table(gui.run(topic.parameters_and_buffers, features=features.value)),
        note="The `Scaler` class above the demo (see the module source) holds one tensor of each kind. Read the table row by row: only the last row, a plain attribute, is ignored by everything.",
    )


@app.cell
def _(mo):
    hidden = mo.ui.slider(2, 32, value=8, label="hidden", show_value=True)
    blocks = mo.ui.slider(1, 4, value=2, label="blocks", show_value=True)
    mo.hstack([hidden, blocks], justify="start", gap=2)
    return blocks, hidden


@app.cell
def _(gui, hidden, topic):
    gui.demo(
        topic.module_traversal,
        gui.facts(gui.run(topic.module_traversal, hidden=hidden.value)),
        note="`hidden` changes the shapes and the counts; the names stay the same because they come from attribute names.",
    )


@app.cell
def _(blocks, gui, hidden, mo, topic, viz):
    _rows = gui.run(topic.module_tree, hidden=hidden.value, blocks=blocks.value)
    gui.demo(
        topic.module_tree,
        mo.vstack([mo.mermaid(viz.nn.module_tree_mermaid(_rows)), gui.table(_rows)]),
        note="Each box is a module: attribute name, class, parameters in its subtree. Add blocks or widen them and watch where the parameters go.",
    )


@app.cell
def _(mo):
    strict = mo.ui.switch(value=False, label="strict")
    assign = mo.ui.switch(value=False, label="assign")
    mo.hstack([strict, assign], justify="start", gap=2)
    return assign, strict


@app.cell
def _(assign, gui, strict, topic):
    gui.demo(
        topic.state_dict_roundtrip,
        gui.facts(gui.run(topic.state_dict_roundtrip, strict=strict.value, assign=assign.value)),
        note="The checkpoint misses `head.bias` and has one stray key. Turn `strict` on to see the error (and that the weights were copied anyway); turn `assign` on to see the model alias the checkpoint's tensors.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.state_dict_hooks, gui.facts(gui.run(topic.state_dict_hooks)))


@app.cell
def _(mo):
    p_drop = mo.ui.slider(0.0, 0.9, step=0.1, value=0.5, label="dropout p", show_value=True)
    p_drop
    return (p_drop,)


@app.cell
def _(gui, p_drop, topic):
    gui.demo(
        topic.modes_and_grad,
        gui.facts(gui.run(topic.modes_and_grad, p_drop=p_drop.value)),
        note="With p = 0 dropout does nothing, so even training mode becomes deterministic.",
    )


@app.cell
def _(mo):
    from torch_tour.env import available_devices

    device = mo.ui.dropdown(["auto", *available_devices()], value="auto", label="device")
    device
    return (device,)


@app.cell
def _(device, gui, topic):
    gui.demo(
        topic.conversions,
        gui.facts(gui.run(topic.conversions, device=device.value)),
        note="`Module.cuda()`, `.xpu()`, `.mtia()` and `.ipu()` are shorthands for `.to(device)`; this demo uses `.to(pick_device())` so it runs everywhere.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.apply_init, gui.facts(gui.run(topic.apply_init)))


@app.cell
def _(mo):
    layers = mo.ui.slider(1, 6, value=3, label="layers", show_value=True)
    layers
    return (layers,)


@app.cell
def _(gui, layers, topic):
    gui.demo(
        topic.containers,
        gui.table(gui.run(topic.containers, layers=layers.value)),
        note="The first row is the bug: the same layers in a Python list contribute zero parameters.",
    )


@app.cell
def _(mo):
    scale = mo.ui.slider(
        0.0,
        4.0,
        step=0.5,
        value=0.0,
        label="pre-hook input scale (0 = leave the input alone)",
        show_value=True,
    )
    scale
    return (scale,)


@app.cell
def _(gui, scale, topic):
    gui.demo(topic.forward_hooks, gui.facts(gui.run(topic.forward_hooks, scale=scale.value)))


@app.cell
def _(mo):
    depth = mo.ui.slider(2, 20, value=8, label="depth", show_value=True)
    activation = mo.ui.dropdown(
        ["tanh", "relu", "sigmoid", "identity"], value="tanh", label="activation"
    )
    gain = mo.ui.slider(0.25, 3.0, step=0.25, value=1.0, label="weight gain", show_value=True)
    mo.hstack([depth, activation, gain], justify="start", gap=2)
    return activation, depth, gain


@app.cell
def _(activation, depth, gain, gui, topic, viz):
    from torch_tour.env import Unavailable

    _s = gui.run(
        topic.activation_and_gradient_capture,
        depth=depth.value,
        activation=activation.value,
        gain=gain.value,
    )
    _out = (
        _s
        if isinstance(_s, Unavailable)
        else gui.figure(
            viz.nn.bars_by_layer(
                {
                    "activation std": _s["activation std"],
                    "gradient norm": _s["gradient norm"],
                },
                _s["layers"],
                logy=True,
                title="captured by hooks, per layer (log scale)",
            )
        )
    )
    gui.demo(
        topic.activation_and_gradient_capture,
        _out,
        note="Forward hooks record the spread of each activation, backward hooks the gradient norm arriving at it. Gain below 1 makes both shrink with depth; with ReLU it takes a gain of about √2 ≈ 1.41 (the slider's 1.5 is close) to keep them level.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.global_hooks,
        gui.facts(gui.run(topic.global_hooks)),
        note="Backward events arrive in reverse order of the forward pass.",
    )


@app.cell
def _(mo):
    in_features = mo.ui.slider(
        1, 32, value=7, label="in_features of the first batch", show_value=True
    )
    channels = mo.ui.slider(1, 8, value=3, label="image channels", show_value=True)
    mo.hstack([in_features, channels], justify="start", gap=2)
    return channels, in_features


@app.cell
def _(channels, gui, in_features, topic):
    gui.demo(
        topic.lazy_modules,
        gui.facts(
            gui.run(topic.lazy_modules, in_features=in_features.value, channels=channels.value)
        ),
        note="The weight shapes follow whatever the first input looked like.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.module_tracker, gui.facts(gui.run(topic.module_tracker)))


@app.cell
def _(gui, topic):
    gui.demo(topic.aliases, gui.facts(gui.run(topic.aliases)))


if __name__ == "__main__":
    app.run()
