import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/14 · Autograd mechanics and the graph",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t14_autograd as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    flow_w = mo.ui.slider(-3.0, 3.0, step=0.1, value=1.5, label="w", show_value=True)
    flow_x = mo.ui.slider(-3.0, 3.0, step=0.1, value=2.0, label="x", show_value=True)
    flow_b = mo.ui.slider(-3.0, 3.0, step=0.1, value=-1.0, label="b", show_value=True)
    flow_target = mo.ui.slider(-1.0, 1.0, step=0.1, value=0.5, label="target", show_value=True)
    mo.hstack([flow_w, flow_x, flow_b, flow_target], justify="start", gap=2)
    return flow_b, flow_target, flow_w, flow_x


@app.cell
def _(flow_b, flow_target, flow_w, flow_x, gui, topic, viz):
    _r = gui.run(
        topic.gradient_flow,
        w=flow_w.value,
        x=flow_x.value,
        b=flow_b.value,
        target=flow_target.value,
    )
    gui.demo(
        topic.gradient_flow,
        gui.figure(viz.autograd.flow_figure(_r["nodes"], _r["edges"])),
        note="Move the sliders. Push `w·x + b` far from zero and tanh saturates: its local "
        "derivative shrinks and every gradient to its left shrinks with it.",
    )


@app.cell
def _(mo):
    ab_a = mo.ui.slider(-3.0, 3.0, step=0.5, value=2.0, label="x", show_value=True)
    ab_b = mo.ui.slider(-3.0, 3.0, step=0.5, value=3.0, label="y", show_value=True)
    mo.hstack([ab_a, ab_b], justify="start", gap=2)
    return ab_a, ab_b


@app.cell
def _(ab_a, ab_b, gui, topic):
    gui.demo(
        topic.backward_and_grad,
        gui.facts(gui.run(topic.backward_and_grad, a=ab_a.value, b=ab_b.value)),
    )


@app.cell
def _(mo):
    jac_n = mo.ui.slider(2, 8, value=4, label="n", show_value=True)
    jac_n
    return (jac_n,)


@app.cell
def _(gui, jac_n, mo, topic, viz):
    _r = gui.run(topic.grad_options, n=jac_n.value)
    gui.demo(
        topic.grad_options,
        mo.vstack(
            [
                mo.md("**The errors each option prevents**"),
                gui.facts(_r["errors"]),
                gui.facts({k: v for k, v in _r.items() if k not in ("errors", "jacobian")}),
                gui.figure(
                    viz.autograd.signed_heatmap(
                        _r["jacobian"],
                        title="Jacobian from one call with is_grads_batched=True",
                        xlabel="input x_j",
                        ylabel="output y_i",
                    )
                ),
            ]
        ),
    )


@app.cell
def _(mo, topic):
    expression = mo.ui.dropdown(
        list(topic.EXPRESSIONS), value=topic.EXPRESSIONS[0], label="expression"
    )
    expression
    return (expression,)


@app.cell
def _(expression, gui, mo, topic, viz):
    _r = gui.run(topic.graph_walk, expression=expression.value)
    gui.demo(
        topic.graph_walk,
        mo.vstack(
            [
                mo.mermaid(viz.autograd.graph_mermaid(_r["nodes"], _r["edges"])),
                gui.facts({k: v for k, v in _r.items() if k not in ("nodes", "edges")}),
            ]
        ),
        note="Rounded nodes are leaves, boxes are operations. Arrows follow the forward pass; "
        "backward walks them in reverse. Constants (the data and the target) have no node.",
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.leaf_and_nonleaf)
    gui.demo(
        topic.leaf_and_nonleaf,
        mo.vstack(
            [
                gui.table(_r["rows"]),
                gui.facts(_r["facts"]),
                mo.md("**Errors**"),
                gui.facts(_r["errors"]),
            ]
        ),
    )


@app.cell
def _(mo):
    repeats = mo.ui.slider(1, 6, value=3, label="backward calls", show_value=True)
    set_to_none = mo.ui.switch(value=True, label="set_to_none")
    mo.hstack([repeats, set_to_none], justify="start", gap=2)
    return repeats, set_to_none


@app.cell
def _(gui, repeats, set_to_none, topic):
    gui.demo(
        topic.accumulation_and_zeroing,
        gui.facts(
            gui.run(
                topic.accumulation_and_zeroing,
                repeats=repeats.value,
                set_to_none=set_to_none.value,
            )
        ),
        note="Switch `set_to_none` off: the gradient becomes zeros instead of `None`, and the "
        "optimizer step that follows is no longer skipped.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.gradient_layout, gui.facts(gui.run(topic.gradient_layout)))


@app.cell
def _(mo):
    order = mo.ui.slider(1, 5, value=3, label="order", show_value=True)
    order
    return (order,)


@app.cell
def _(gui, mo, order, topic, viz):
    _r = gui.run(topic.higher_order, order=order.value)
    gui.demo(
        topic.higher_order,
        mo.vstack(
            [
                gui.figure(
                    viz.autograd.curves(
                        _r["x"], _r["curves"], title="tanh and its derivatives, all from autograd"
                    )
                ),
                gui.facts({k: v for k, v in _r.items() if k not in ("x", "curves")}),
            ]
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.grad_modes,
        gui.table(gui.run(topic.grad_modes)),
        note="`enable_grad` inside `inference_mode` flips the grad flag but the result is still "
        "an inference tensor that does not require grad.",
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.inference_tensor_limits)
    gui.demo(
        topic.inference_tensor_limits,
        mo.vstack(
            [gui.facts(_r["errors"]), gui.facts({k: v for k, v in _r.items() if k != "errors"})]
        ),
    )


@app.cell
def _(mo):
    hook_scale = mo.ui.slider(0.0, 20.0, step=0.5, value=10.0, label="scale", show_value=True)
    hook_scale
    return (hook_scale,)


@app.cell
def _(gui, hook_scale, mo, topic):
    _r = gui.run(topic.tensor_hooks, scale=hook_scale.value)
    gui.demo(
        topic.tensor_hooks,
        mo.vstack(
            [
                mo.md(
                    "\n".join(f"{_i}. {_line}" for _i, _line in enumerate(_r["order of calls"], 1))
                ),
                gui.facts({k: v for k, v in _r.items() if k != "order of calls"}),
            ]
        ),
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.node_hooks)
    gui.demo(
        topic.node_hooks,
        mo.vstack(
            [
                mo.plain_text("\n".join(_r["log"])),
                gui.facts({k: v for k, v in _r.items() if k != "log"}),
            ]
        ),
        note="In the first pass only the gradient at the edge is wanted, so the engine does not "
        "compute the other input of the multiplication: its entry is `None`.",
    )


@app.cell
def _(mo):
    saved_rows = mo.ui.slider(32, 1024, step=32, value=256, label="rows", show_value=True)
    saved_half = mo.ui.switch(value=True, label="pack as float16")
    mo.hstack([saved_rows, saved_half], justify="start", gap=2)
    return saved_half, saved_rows


@app.cell
def _(Unavailable, gui, mo, saved_half, saved_rows, topic, viz):
    _r = gui.run(topic.saved_tensors, rows=saved_rows.value, half=saved_half.value)
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {
                            "kept as float32": _r["bytes if kept as float32"] / 1024,
                            "as packed": _r["bytes held for backward"] / 1024,
                        },
                        ylabel="kB held for backward",
                    )
                ),
                gui.facts(_r),
            ]
        )
    )
    gui.demo(topic.saved_tensors, _out)


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.inplace_and_versions)
    gui.demo(
        topic.inplace_and_versions,
        mo.vstack(
            [gui.facts(_r["versions"]), gui.facts({k: v for k, v in _r.items() if k != "versions"})]
        ),
        note='Read the message as: "the tensor that is *output 0 of Exp* was saved at version 0 '
        'and is now at version 1".',
    )


@app.cell
def _(mo):
    check_nan = mo.ui.switch(value=True, label="check_nan")
    check_nan
    return (check_nan,)


@app.cell
def _(check_nan, gui, topic):
    gui.demo(
        topic.anomaly_detection,
        gui.facts(gui.run(topic.anomaly_detection, check_nan=check_nan.value)),
        note="With `check_nan` off, anomaly mode still records forward tracebacks for errors "
        "raised in backward, but no longer stops at the first NaN.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.multithreading, gui.facts(gui.run(topic.multithreading)))


if __name__ == "__main__":
    app.run()
