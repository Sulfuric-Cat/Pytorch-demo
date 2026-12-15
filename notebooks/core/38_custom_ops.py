import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/38 · Custom operators and __torch_function__",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t38_custom_ops as topic
    from torch_tour.env import Unavailable

    def shown(result, render):
        """Render a result, or pass an Unavailable on for gui.demo to explain."""
        return result if isinstance(result, Unavailable) else render(result)

    return Unavailable, gui, mo, shown, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo, viz):
    mo.vstack(
        [
            mo.md(
                "**Where each registration plugs in.** An operator call passes these layers "
                "from the top. Each `torch.library.register_*` function adds a rule for one "
                "layer. Without a rule most layers pass the call on; a custom_op without an "
                "autograd or fake rule raises once backward or tracing needs one."
            ),
            mo.mermaid(
                viz.compiler.dispatch_mermaid(
                    ["python", "vmap", "autocast", "autograd", "dispatch", "fake", "kernel"]
                )
            ),
        ]
    )


@app.cell
def _(mo):
    scale = mo.ui.slider(0.5, 4.0, step=0.5, value=2.0, label="scale", show_value=True)
    scale
    return (scale,)


@app.cell
def _(Unavailable, gui, mo, scale, topic, viz):
    _r = gui.run(topic.custom_op_basics, scale=scale.value)
    gui.demo(
        topic.custom_op_basics,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                mo.mermaid(viz.compiler.dispatch_mermaid(["kernel", "fake", "autograd"])),
                gui.facts({k: v for k, v in _r.items() if k != "before registrations"}),
                mo.md("**Before register_fake and register_autograd**"),
                gui.facts(_r["before registrations"]),
            ]
        ),
        note="Green: the layers this operator has rules for after the demo. The errors in the "
        "last table are the ones you get before adding them; each names the function to call.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.schemas,
        gui.table(gui.run(topic.schemas)),
        note="`int` becomes `SymInt` so that sizes can stay symbolic under torch.compile; "
        "`(a1!)` marks an argument the operator writes to.",
    )


@app.cell
def _(mo):
    size = mo.ui.slider(2, 16, value=4, label="input size", show_value=True)
    size
    return (size,)


@app.cell
def _(Unavailable, gui, mo, size, topic, viz):
    _r = gui.run(topic.opcheck_matrix, size=size.value)
    _messages = (
        {}
        if isinstance(_r, Unavailable)
        else {
            f"{_op}: {_check}": _text
            for _op, _checks in _r["first failure message per check"].items()
            for _check, _text in _checks.items()
        }
    )
    gui.demo(
        topic.opcheck_matrix,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.compiler.check_matrix(_r["verdicts"], title="opcheck tests and gradcheck")
                ),
                mo.accordion({"The failure messages": gui.facts(_messages)}),
            ]
        ),
        note="Read each row: a plain call of every one of these operators works. opcheck "
        "catches the undeclared write, the wrong fake dtype and the aliasing output; only "
        "gradcheck notices the wrong derivative. Use both.",
    )


@app.cell
def _(mo):
    batch = mo.ui.slider(1, 16, value=4, label="vmap batch", show_value=True)
    batch
    return (batch,)


@app.cell
def _(Unavailable, batch, gui, mo, topic, viz):
    _r = gui.run(topic.more_registrations, batch=batch.value)
    gui.demo(
        topic.more_registrations,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                mo.mermaid(viz.compiler.dispatch_mermaid(["vmap", "autocast", "dispatch"])),
                gui.facts(_r),
            ]
        ),
        note="Under autocast both versions return bfloat16, for different reasons: without a "
        "rule the matmul inside the operator is autocast; with the rule the kernel already "
        "receives bfloat16 inputs.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.kernels_per_device, gui.facts(gui.run(topic.kernels_per_device)))


@app.cell
def _(mo):
    n = mo.ui.slider(2, 12, value=6, label="input length", show_value=True)
    n
    return (n,)


@app.cell
def _(Unavailable, gui, mo, n, topic):
    _r = gui.run(topic.in_export_and_compile, n=n.value)
    gui.demo(
        topic.in_export_and_compile,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.table(_r["same code, called directly and as an operator"]),
                gui.facts(
                    {
                        k: v
                        for k, v in _r.items()
                        if k != "same code, called directly and as an operator"
                    }
                ),
            ]
        ),
        note="Plain Python on tensor values breaks torch.compile's graph and stops torch.export. "
        "The same code inside a custom operator is one opaque node: the tracers only need its "
        "fake implementation.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.low_level_library,
        gui.facts(gui.run(topic.low_level_library)),
        note="Prefer custom_op. The Library API is what it is built on, and what you need for "
        "fallthroughs, per-dispatch-key kernels and overriding existing kernels.",
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.operator_tags)
    gui.demo(
        topic.operator_tags,
        mo.vstack(
            [
                gui.table(_r["tags of some aten operators"]),
                gui.facts({k: v for k, v in _r.items() if k != "tags of some aten operators"}),
            ]
        ),
    )


@app.cell
def _(gui):
    triton_button = gui.run_button("Compile the Triton operator")
    triton_button
    return (triton_button,)


@app.cell
def _(gui, mo, shown, topic, triton_button):
    gui.demo(
        topic.triton_custom_op,
        shown(gui.run(topic.triton_custom_op), gui.facts)
        if triton_button.value
        else mo.md("*Press the button to run this demo.*"),
    )


@app.cell
def _(mo):
    lo = mo.ui.slider(-2.0, 2.0, step=0.25, value=0.0, label="lower bound", show_value=True)
    width = mo.ui.slider(0.0, 2.0, step=0.25, value=1.0, label="width", show_value=True)
    mo.hstack([lo, width], justify="start", gap=2)
    return lo, width


@app.cell
def _(gui, lo, topic, width):
    gui.demo(
        topic.duck_typed,
        gui.facts(gui.run(topic.duck_typed, lo=lo.value, width=width.value)),
        note="Interval is not a Tensor. Only functions it registers work; for anything else "
        "every handler returns NotImplemented and torch raises a TypeError.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.tensor_subclass,
        gui.facts(gui.run(topic.tensor_subclass)),
        note="The subclass sees the method calls (`torch.Tensor.mul`), and the result keeps its "
        "type. With redispatch_function only the outer call and `mul` are seen: `+ 1` runs on "
        "a plain Tensor.",
    )


@app.cell
def _(mo):
    top = mo.ui.slider(5, 30, value=12, label="namespaces shown", show_value=True)
    top
    return (top,)


@app.cell
def _(Unavailable, gui, mo, top, topic, viz):
    _r = gui.run(topic.override_registry, top=top.value)
    _key = "overridable functions per namespace (largest)"
    gui.demo(
        topic.override_registry,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        _r[_key],
                        ylabel="functions that dispatch to __torch_function__",
                        horizontal=True,
                    )
                ),
                gui.facts({k: v for k, v in _r.items() if k != _key}),
            ]
        ),
    )


@app.cell
def _(mo):
    frames = mo.ui.slider(1, 10, value=4, label="C++ frames", show_value=True)
    frames
    return (frames,)


@app.cell
def _(frames, gui, topic):
    gui.demo(
        topic.utils_other,
        gui.facts(gui.run(topic.utils_other, frames=frames.value)),
        note="The PrivateUse1 helpers are listed but not called: they rename a dispatch key "
        "for the whole process and only make sense with a C++ backend extension.",
    )


if __name__ == "__main__":
    app.run()
