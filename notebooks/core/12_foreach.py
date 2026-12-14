import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="core/12 · Foreach operations")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.core import t12_foreach as topic
    from torch_tour.env import Unavailable, available_devices

    return Unavailable, available_devices, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    mo.md("""
    `torch.foreach` is new as a public module in 2.15. Code that used the private
    spellings keeps working: `torch._foreach_add(xs, 1)` and `torch.foreach.add(xs, 1)`
    call the same operator. The public functions make every required operand
    positional-only, every option keyword-only, and name the list argument `inputs`.
    """)


@app.cell
def _(mo):
    basics_scale = mo.ui.slider(-3.0, 3.0, step=0.5, value=3.0, label="scale", show_value=True)
    basics_scale
    return (basics_scale,)


@app.cell
def _(basics_scale, gui, topic):
    gui.demo(
        topic.foreach_basics,
        gui.facts(gui.run(topic.foreach_basics, scale=basics_scale.value)),
    )


@app.cell
def _(mo):
    forms_alpha = mo.ui.slider(-2.0, 4.0, step=0.5, value=2.0, label="alpha", show_value=True)
    forms_alpha
    return (forms_alpha,)


@app.cell
def _(forms_alpha, gui, topic):
    gui.demo(
        topic.operand_forms,
        gui.table(gui.run(topic.operand_forms, alpha=forms_alpha.value)),
        note="inputs = [ones(2), full((3,), 2.)], others = [tensor([10., 20.]), tensor([1., 2., 3.])].",
    )


@app.cell
def _(mo):
    gallery_seed = mo.ui.number(0, 99, value=0, label="seed of the input list")
    gallery_seed
    return (gallery_seed,)


@app.cell
def _(Unavailable, gallery_seed, gui, mo, topic):
    _rows = gui.run(topic.foreach_gallery, seed=gallery_seed.value)
    _summary = (
        ""
        if isinstance(_rows, Unavailable)
        else f"{len(_rows)} functions, {sum(_r['equals the loop'] for _r in _rows)} equal the loop."
    )
    gui.demo(
        topic.foreach_gallery,
        _rows
        if isinstance(_rows, Unavailable)
        else mo.vstack([mo.md(_summary), gui.table(_rows, page_size=30)]),
        note="Every function returns one tensor per input position, so the shapes follow the input list.",
    )


@app.cell
def _(mo):
    opt_steps = mo.ui.slider(5, 200, step=5, value=30, label="steps", show_value=True)
    opt_lr = mo.ui.dropdown(["0.001", "0.01", "0.05", "0.1"], value="0.01", label="learning rate")
    opt_momentum = mo.ui.slider(0.0, 0.99, step=0.01, value=0.9, label="momentum", show_value=True)
    mo.hstack([opt_steps, opt_lr, opt_momentum], justify="start", gap=2)
    return opt_lr, opt_momentum, opt_steps


@app.cell
def _(Unavailable, gui, mo, opt_lr, opt_momentum, opt_steps, topic, viz):
    _r = gui.run(
        topic.optimizers_from_foreach,
        steps=opt_steps.value,
        lr=float(opt_lr.value),
        momentum=opt_momentum.value,
    )
    gui.demo(
        topic.optimizers_from_foreach,
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.line_chart(_r["loss"], ylabel="training loss (torch.optim run)")),
                gui.facts({_k: _v for _k, _v in _r.items() if _k != "loss"}),
            ]
        ),
        note="A difference of 0.0 means the foreach version reproduced torch.optim bit for bit.",
    )


@app.cell
def _(available_devices, mo):
    time_size = mo.ui.dropdown(
        {"1": 1, "16": 16, "256": 256, "4096": 4096}, value="16", label="elements per tensor"
    )
    time_device = mo.ui.dropdown(["auto", *available_devices()], value="auto", label="device")
    time_button = mo.ui.run_button(label="Time again")
    mo.hstack([time_size, time_device, time_button], justify="start", gap=2)
    return time_button, time_device, time_size


@app.cell
def _(Unavailable, gui, mo, time_button, time_device, time_size, topic, viz):
    time_button
    _rows = gui.run(topic.loop_vs_foreach, tensor_size=time_size.value, device=time_device.value)
    gui.demo(
        topic.loop_vs_foreach,
        _rows
        if isinstance(_rows, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    # Longest list first: the legend sits bottom right, by the short bars.
                    viz.perf.grouped_bars(
                        [f"{_r['tensors']} tensors" for _r in _rows[::-1]],
                        {
                            "Python loop": [_r["loop (µs per step)"] for _r in _rows[::-1]],
                            "torch.foreach": [_r["foreach (µs per step)"] for _r in _rows[::-1]],
                        },
                        xlabel="µs per update of the whole list (log scale)",
                        logx=True,
                    )
                ),
                gui.table(_rows),
            ]
        ),
        note=(
            "On a CPU the foreach call saves the Python overhead per tensor. On a GPU it "
            "can also replace one kernel launch per tensor by a few fused launches. With "
            "larger tensors the arithmetic takes a bigger share and the gap narrows."
        ),
    )


if __name__ == "__main__":
    app.run()
