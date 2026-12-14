import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/15 · Custom Function and gradient checking",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t15_custom_function as topic

    return gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    scale_k = mo.ui.slider(-2.0, 2.0, step=0.25, value=0.5, label="k", show_value=True)
    scale_k
    return (scale_k,)


@app.cell
def _(gui, scale_k, topic):
    gui.demo(
        topic.function_anatomy,
        gui.facts(gui.run(topic.function_anatomy, k=scale_k.value)),
        note="`needs_input_grad` is `(True, False)`: `x` requires grad, the Python float `k` cannot.",
    )


@app.cell
def _(mo):
    levels = mo.ui.slider(1, 10, value=4, label="levels", show_value=True)
    ste_lr = mo.ui.slider(0.05, 0.5, step=0.05, value=0.2, label="learning rate", show_value=True)
    mo.hstack([levels, ste_lr], justify="start", gap=2)
    return levels, ste_lr


@app.cell
def _(gui, levels, mo, ste_lr, topic, viz):
    _r = gui.run(topic.straight_through, levels=levels.value, lr=ste_lr.value)
    _steps = list(range(len(_r["paths"]["straight-through"])))
    gui.demo(
        topic.straight_through,
        mo.vstack(
            [
                gui.figure(
                    viz.autograd.curves(
                        _r["x"], _r["curves"], title="the quantiser and the two gradients"
                    )
                ),
                gui.figure(
                    viz.autograd.curves(
                        _steps,
                        {**_r["paths"], "target": [_r["target"]] * len(_steps)},
                        xlabel="step",
                        ylabel="p",
                        title="learning p through the quantiser",
                        dashed=("target",),
                    )
                ),
                gui.facts({k: v for k, v in _r.items() if k.startswith("final")}),
            ]
        ),
        note="With `torch.round` the gradient is zero and `p` never moves. With the STE it moves "
        "until the quantised value brackets the target, then hops across a rounding boundary.",
    )


@app.cell
def _(mo):
    clip_limit = mo.ui.slider(0.25, 3.0, step=0.25, value=1.0, label="limit", show_value=True)
    clip_limit
    return (clip_limit,)


@app.cell
def _(clip_limit, gui, mo, topic, viz):
    _r = gui.run(topic.clipped_gradient, limit=clip_limit.value)
    gui.demo(
        topic.clipped_gradient,
        mo.vstack(
            [
                gui.figure(
                    viz.autograd.curves(
                        _r["x"], _r["curves"], ylabel="d loss / dx", title="loss = x²/2"
                    )
                ),
                gui.facts({k: v for k, v in _r.items() if k not in ("x", "curves")}),
            ]
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.output_marks, gui.facts(gui.run(topic.output_marks)))


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.inplace_function)
    gui.demo(
        topic.inplace_function,
        mo.vstack(
            [
                mo.md("**with `mark_dirty`**"),
                gui.facts(_r["with mark_dirty"]),
                mo.md("**without `mark_dirty`**"),
                gui.facts(_r["without mark_dirty"]),
                gui.facts({k: v for k, v in _r.items() if not k.startswith("with")}),
            ]
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.double_backward,
        gui.facts(gui.run(topic.double_backward)),
        note="The NumPy version returns a number, and it is wrong: the part of the second "
        "derivative that flows through the local derivative `3x²` is missing.",
    )


@app.cell
def _(gui, mo, topic):
    _r = gui.run(topic.transforms_support)
    gui.demo(
        topic.transforms_support,
        mo.vstack(
            [gui.facts(_r["errors"]), gui.facts({k: v for k, v in _r.items() if k != "errors"})]
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.grad_buffers, gui.facts(gui.run(topic.grad_buffers)))


@app.cell
def _(gui, topic):
    gui.demo(topic.function_classes, gui.table(gui.run(topic.function_classes)))


@app.cell
def _(mo):
    wrong_factor = mo.ui.slider(
        0.0, 6.0, step=0.5, value=2.0, label="factor in the wrong backward", show_value=True
    )
    check_n = mo.ui.slider(2, 6, value=3, label="n", show_value=True)
    mo.hstack([wrong_factor, check_n], justify="start", gap=2)
    return check_n, wrong_factor


@app.cell
def _(check_n, gui, mo, topic, viz, wrong_factor):
    _r = gui.run(topic.gradcheck_pass_and_fail, wrong_factor=wrong_factor.value, n=check_n.value)
    gui.demo(
        topic.gradcheck_pass_and_fail,
        mo.vstack(
            [
                gui.figure(
                    viz.autograd.matrix_pair(
                        {
                            "numerical (finite differences)": _r["numerical"],
                            "analytical (from backward)": _r["analytical"],
                        },
                        title="the two Jacobians gradcheck compares",
                    )
                ),
                mo.plain_text(_r["gradcheck(wrong)"]),
                gui.facts(
                    {
                        k: v
                        for k, v in _r.items()
                        if k not in ("numerical", "analytical", "gradcheck(wrong)")
                    }
                ),
            ]
        ),
        note="Set the factor to 3 and the wrong backward becomes right: the panels match and "
        "gradcheck passes.",
    )


@app.cell
def _(mo):
    fd_point = mo.ui.slider(-2.0, 4.0, step=0.5, value=1.5, label="x", show_value=True)
    fd_point
    return (fd_point,)


@app.cell
def _(fd_point, gui, mo, topic, viz):
    _r = gui.run(topic.gradcheck_precision, point=fd_point.value)
    gui.demo(
        topic.gradcheck_precision,
        mo.vstack(
            [
                gui.figure(
                    viz.autograd.curves(
                        _r["eps"],
                        _r["relative error"],
                        xlabel="eps (gradcheck's default is 1e-6)",
                        ylabel="relative error of the finite difference",
                        title="central difference of exp at x",
                        logx=True,
                        logy=True,
                    )
                ),
                gui.facts({k: v for k, v in _r.items() if k not in ("eps", "relative error")}),
            ]
        ),
        note="At eps = 1e-6 the float64 estimate is good to about ten digits; the float32 one is "
        "off by several percent, far above the tolerance.",
    )


if __name__ == "__main__":
    app.run()
