import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/28 · Training loop, live curves and TensorBoard",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, tb, viz
    from torch_tour.core import t28_training_loop as topic

    return gui, mo, tb, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo, viz):
    def curves_of(records, layers=False):
        """Loss, accuracy, learning rate and gradient norm of a run, one panel each."""
        _panels = {
            "loss": {"train": [r.loss for r in records], "val": [r.val_loss for r in records]},
            "accuracy": {
                "train": [r.accuracy for r in records],
                "val": [r.val_accuracy for r in records],
            },
            "learning rate": {"lr": [r.lr for r in records]},
            "gradient norm": {"all parameters": [r.grad_norm for r in records]},
        }
        if layers and records[0].layer_grad_norms:
            _panels["gradient norm"] = {
                name: [r.layer_grad_norms[name] for r in records]
                for name in records[0].layer_grad_norms
                if name.endswith("weight")
            }
        return gui.figure(
            viz.training.curve_panels(
                _panels, columns=2, log=["loss", "gradient norm"], panel_height=2.3
            )
        )

    def boundary_of(records, problem):
        """The most recent decision boundary in a run, over the train and validation points."""
        _latest = next((r for r in reversed(records) if r.boundary is not None), None)
        if _latest is None:
            return mo.md("*The first boundary appears after a few steps.*")
        return gui.figure(
            viz.training.boundary_grid(
                problem.grid_x,
                problem.grid_y,
                _latest.boundary,
                problem.x_train,
                problem.y_train,
                extra=(problem.x_val, problem.y_val),
                title=f"decision boundary after step {_latest.step}",
            )
        )

    return boundary_of, curves_of


@app.cell
def _(gui, mo):
    hand_dataset = mo.ui.dropdown(["moons", "spirals", "blobs"], value="moons", label="dataset")
    hand_steps = mo.ui.slider(50, 600, step=50, value=200, label="steps", show_value=True)
    hand_batch = mo.ui.dropdown([8, 32, 128], value=32, label="batch size")
    hand_lr = mo.ui.slider(0.01, 1.0, step=0.01, value=0.05, label="lr", show_value=True)
    hand_clip = mo.ui.slider(0.1, 5.0, step=0.1, value=1.0, label="clip norm", show_value=True)
    # A few hundred optimizer steps: training waits for the button.
    hand_button = gui.run_button("Train")
    mo.hstack(
        [hand_dataset, hand_steps, hand_batch, hand_lr, hand_clip, hand_button], justify="start"
    )
    return (
        hand_batch,
        hand_button,
        hand_clip,
        hand_dataset,
        hand_lr,
        hand_steps,
    )


@app.cell
def _(
    curves_of,
    gui,
    hand_batch,
    hand_button,
    hand_clip,
    hand_dataset,
    hand_lr,
    hand_steps,
    mo,
    topic,
):
    def _render(records):
        return gui.demo(
            topic.loop_by_hand,
            mo.vstack([curves_of(records), gui.facts(topic.summarize(records))]),
            note=(
                "Read the code top to bottom: it is the whole loop. The gradient-norm panel "
                "shows the norm *before* clipping; raise the lr and watch it spike past the "
                "clip threshold."
            ),
        )

    if hand_button.value:
        gui.live(
            topic.loop_by_hand(
                dataset=hand_dataset.value,
                steps=hand_steps.value,
                batch_size=hand_batch.value,
                lr=hand_lr.value,
                clip=hand_clip.value,
            ),
            _render,
            every=20,
        )
    else:
        mo.output.replace(
            gui.demo(topic.loop_by_hand, mo.md("*Press **Train** to run this demo.*"))
        )


@app.cell
def _(gui, mo):
    dataset = mo.ui.dropdown(["moons", "spirals", "blobs"], value="moons", label="dataset")
    width = mo.ui.slider(2, 128, step=2, value=32, label="width", show_value=True)
    depth = mo.ui.slider(1, 6, value=2, label="depth", show_value=True)
    optimizer = mo.ui.dropdown(
        ["sgd", "momentum", "adam", "adamw"], value="adam", label="optimizer"
    )
    lr = mo.ui.dropdown([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0], value=0.01, label="lr")
    steps = mo.ui.slider(100, 1000, step=100, value=300, label="steps", show_value=True)
    noise = mo.ui.slider(0.0, 0.5, step=0.05, value=0.2, label="data noise", show_value=True)
    fit_button = gui.run_button("Train")
    mo.vstack(
        [
            mo.hstack([dataset, width, depth, optimizer, lr], justify="start", gap=2),
            mo.hstack([steps, noise, fit_button], justify="start", gap=2),
        ]
    )
    return dataset, depth, fit_button, lr, noise, optimizer, steps, width


@app.cell
def _(
    boundary_of,
    curves_of,
    dataset,
    depth,
    fit_button,
    gui,
    lr,
    mo,
    noise,
    optimizer,
    steps,
    tb,
    topic,
    width,
):
    _problem = topic.make_problem(dataset.value, noise=noise.value)

    def _render(records):
        return gui.demo(
            topic.fit_mlp,
            mo.vstack(
                [
                    boundary_of(records, _problem),
                    curves_of(records, layers=True),
                    gui.facts(topic.summarize(records)),
                ]
            ),
            note=(
                "Filled dots are training points, hollow ones validation points. The gradient "
                "panel has one line per weight matrix, first layer first. Try spirals with "
                "depth 1 (it cannot bend enough), or depth 6 with plain sgd (the first layers' "
                "gradients are tiny). Logged to TensorBoard under `runs/core-28`."
            ),
        )

    if fit_button.value:
        _writer = tb.make_writer(topic.TOPIC.id)
        gui.live(
            topic.fit_mlp(
                dataset=dataset.value,
                width=width.value,
                depth=depth.value,
                optimizer=optimizer.value,
                lr=lr.value,
                steps=steps.value,
                noise=noise.value,
                writer=_writer,
            ),
            _render,
            every=20,
        )
        _writer.close()
    else:
        mo.output.replace(gui.demo(topic.fit_mlp, mo.md("*Press **Train** to run this demo.*")))


@app.cell
def _(gui, mo):
    over_size = mo.ui.slider(10, 400, step=10, value=40, label="training points", show_value=True)
    over_noise = mo.ui.slider(0.0, 0.6, step=0.05, value=0.35, label="data noise", show_value=True)
    over_width = mo.ui.slider(4, 128, step=4, value=64, label="width", show_value=True)
    over_decay = mo.ui.slider(0.0, 2.0, step=0.1, value=0.0, label="weight_decay", show_value=True)
    over_button = gui.run_button("Train")
    mo.hstack([over_size, over_noise, over_width, over_decay, over_button], justify="start")
    return over_button, over_decay, over_noise, over_size, over_width


@app.cell
def _(
    boundary_of,
    curves_of,
    gui,
    mo,
    over_button,
    over_decay,
    over_noise,
    over_size,
    over_width,
    topic,
):
    _n = over_size.value
    _problem = topic.make_problem(
        "moons", n=_n + 400, noise=over_noise.value, val_fraction=400 / (_n + 400)
    )

    def _render(records):
        return gui.demo(
            topic.overfitting,
            mo.vstack(
                [
                    curves_of(records),
                    boundary_of(records, _problem),
                    gui.facts(topic.summarize(records)),
                ]
            ),
            note=(
                "The loss panel is the lesson: train keeps falling, val turns around. The "
                "boundary grows islands around single noisy training points (filled) that the "
                "validation points (hollow) do not agree with. Then try 400 training points."
            ),
        )

    if over_button.value:
        gui.live(
            topic.overfitting(
                train_size=_n,
                noise=over_noise.value,
                width=over_width.value,
                weight_decay=over_decay.value,
            ),
            _render,
            every=40,
        )
    else:
        mo.output.replace(gui.demo(topic.overfitting, mo.md("*Press **Train** to run this demo.*")))


@app.cell
def _(gui, topic):
    gui.demo(topic.eval_modes, gui.facts(gui.run(topic.eval_modes)))


@app.cell
def _(mo):
    epochs = mo.ui.slider(2, 12, value=6, label="epochs", show_value=True)
    stop_after = mo.ui.slider(1, 11, value=3, label="checkpoint after epoch", show_value=True)
    mo.hstack([epochs, stop_after], justify="start", gap=2)
    return epochs, stop_after


@app.cell
def _(epochs, gui, stop_after, topic):
    gui.demo(
        topic.checkpoint_resume,
        gui.facts(
            gui.run(
                topic.checkpoint_resume,
                epochs=epochs.value,
                stop_after=min(stop_after.value, epochs.value - 1),
            )
        ),
        note="Zero difference only when all four pieces of state are restored.",
    )


@app.cell
def _(gui):
    # Writes a few dozen events, an embedding and a traced graph to disk.
    tour_button = gui.run_button("Write a TensorBoard run")
    tour_button
    return (tour_button,)


@app.cell
def _(gui, mo, topic, tour_button):
    if tour_button.value:
        _t = gui.run(topic.tensorboard_tour)
        _out = mo.vstack(
            [
                mo.md(f"Start the viewer with `{_t['command']}` and open the printed address."),
                gui.table(_t["calls"], page_size=20),
                mo.md("**Tags TensorBoard will find in the run**"),
                gui.facts(
                    _t["tags"] | {f"sub-run {k}": v for k, v in _t["tags in sub-runs"].items()}
                ),
                mo.md("**On disk**"),
                gui.facts(
                    {
                        "log_dir": _t["log_dir"],
                        "event files": _t["event files"],
                        "other files": _t["other files"],
                        **{f"skipped: {k}": v for k, v in _t["skipped"].items()},
                    }
                ),
            ]
        )
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(
        topic.tensorboard_tour,
        _out,
        note="Every `add_*` method once. The table says in which TensorBoard tab each call shows up.",
    )


if __name__ == "__main__":
    app.run()
