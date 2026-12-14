import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/09 · Complex numbers")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t09_complex as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    basics_re = mo.ui.slider(-5.0, 5.0, step=0.5, value=3.0, label="real part", show_value=True)
    basics_im = mo.ui.slider(
        -5.0, 5.0, step=0.5, value=4.0, label="imaginary part", show_value=True
    )
    mo.hstack([basics_re, basics_im], justify="start", gap=2)
    return basics_im, basics_re


@app.cell
def _(basics_im, basics_re, gui, topic):
    gui.demo(
        topic.complex_basics,
        gui.facts(gui.run(topic.complex_basics, re=basics_re.value, im=basics_im.value)),
    )


@app.cell
def _(mo):
    plane_modulus = mo.ui.slider(0.2, 2.0, step=0.1, value=0.8, label="|w|", show_value=True)
    plane_angle = mo.ui.slider(
        -180, 180, step=15, value=60, label="angle of w (degrees)", show_value=True
    )
    mo.hstack([plane_modulus, plane_angle], justify="start", gap=2)
    return plane_angle, plane_modulus


@app.cell
def _(Unavailable, gui, mo, plane_angle, plane_modulus, topic, viz):
    _r = gui.run(
        topic.complex_plane, modulus=plane_modulus.value, angle_degrees=float(plane_angle.value)
    )
    gui.demo(
        topic.complex_plane,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.numerics.complex_plane(_r["points"], marks={"w": complex(_r["w"])})),
                gui.facts(_r["facts"]),
            ]
        ),
        note="The dotted line is the unit circle. Move the sliders: the orange shape is the blue one turned by the angle of `w` and scaled by `|w|`; the green one is its mirror image.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.lazy_conjugation, gui.facts(gui.run(topic.lazy_conjugation)))


@app.cell
def _(mo):
    view_rows = mo.ui.slider(1, 4, value=2, label="rows", show_value=True)
    view_cols = mo.ui.slider(1, 4, value=3, label="cols", show_value=True)
    mo.hstack([view_rows, view_cols], justify="start", gap=2)
    return view_cols, view_rows


@app.cell
def _(gui, topic, view_cols, view_rows):
    gui.demo(
        topic.real_views,
        gui.facts(gui.run(topic.real_views, rows=view_rows.value, cols=view_cols.value)),
    )


@app.cell
def _(mo):
    rotation_angle = mo.ui.slider(
        0, 180, step=15, value=90, label="rotation angle (degrees)", show_value=True
    )
    rotation_angle
    return (rotation_angle,)


@app.cell
def _(gui, rotation_angle, topic):
    gui.demo(
        topic.arithmetic_and_linalg,
        gui.facts(gui.run(topic.arithmetic_and_linalg, angle_degrees=float(rotation_angle.value))),
        note="The eigenvalues of a rotation by θ are exp(±iθ): only at 0° and 180° are they real.",
    )


@app.cell
def _(mo):
    grad_re = mo.ui.slider(-2.0, 2.0, step=0.1, value=0.7, label="x = Re z", show_value=True)
    grad_im = mo.ui.slider(-2.0, 2.0, step=0.1, value=-0.3, label="y = Im z", show_value=True)
    mo.hstack([grad_re, grad_im], justify="start", gap=2)
    return grad_im, grad_re


@app.cell
def _(grad_im, grad_re, gui, topic):
    gui.demo(
        topic.wirtinger_gradient,
        gui.facts(gui.run(topic.wirtinger_gradient, re=grad_re.value, im=grad_im.value)),
        note="Real part of `.grad`: slope along x. Imaginary part: slope along y.",
    )


@app.cell
def _(mo):
    opt_lr = mo.ui.dropdown(["0.02", "0.1", "0.3", "0.6"], value="0.1", label="learning rate")
    opt_steps = mo.ui.slider(10, 200, step=10, value=60, label="steps", show_value=True)
    opt_re = mo.ui.slider(-2.0, 2.0, step=0.25, value=0.5, label="target real", show_value=True)
    opt_im = mo.ui.slider(
        -2.0, 2.0, step=0.25, value=1.5, label="target imaginary", show_value=True
    )
    mo.hstack([opt_lr, opt_steps, opt_re, opt_im], justify="start", gap=2)
    return opt_im, opt_lr, opt_re, opt_steps


@app.cell
def _(gui, mo, opt_im, opt_lr, opt_re, opt_steps, topic, viz):
    import torch as _torch

    from torch_tour.training import history as _history

    _paths, _losses = {}, {}
    for _name in ("SGD", "SGD with momentum", "Adam"):
        # A few dozen steps on one number take milliseconds, so no run button is needed.
        _h = _history(
            list(
                gui.run(
                    topic.optimize_complex_parameter,
                    steps=opt_steps.value,
                    lr=float(opt_lr.value),
                    optimizer=_name,
                    target_re=opt_re.value,
                    target_im=opt_im.value,
                )
            )
        )
        # The path starts at the initial value w = 0.
        _paths[_name] = _torch.complex(
            _torch.tensor([0.0, *_h["re"]]), _torch.tensor([0.0, *_h["im"]])
        )
        _losses[_name] = (_h["step"], _h["loss"])
    gui.demo(
        topic.optimize_complex_parameter,
        mo.vstack(
            [
                gui.figure(
                    viz.numerics.complex_plane(
                        paths=_paths,
                        marks={"target": complex(opt_re.value, opt_im.value)},
                        unit_circle=False,
                        title="path of w from 0 (square) to its final value (dot)",
                    )
                ),
                gui.figure(
                    viz.numerics.curve_panels(
                        {"loss": _losses},
                        xlabels={"loss": "step"},
                        panel_width=4.6,
                        logy=True,
                    )
                ),
            ]
        ),
        note="The demo is run once per optimizer. Plain SGD moves in a straight line because the loss is the same in every direction of the plane.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.optimizer_support,
        gui.table(gui.run(topic.optimizer_support)),
        note="Not reaching the target in 200 steps (Adadelta, Adagrad) is the optimizer's usual pace, not a complex-number problem.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.serialization, gui.facts(gui.run(topic.serialization)))


@app.cell
def _(gui, topic):
    gui.demo(
        topic.unsupported_ops,
        gui.table(gui.run(topic.unsupported_ops), page_size=30),
    )


if __name__ == "__main__":
    app.run()
