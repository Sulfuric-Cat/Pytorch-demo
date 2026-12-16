import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="opacus/01 · DP-SGD with PrivacyEngine",
)


@app.cell
def _():
    import math

    import marimo as mo

    from torch_tour import gui, tb, viz
    from torch_tour.ecosystem.opacus import t01_privacy_engine as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, math, mo, tb, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo):
    tp_noise = mo.ui.dropdown([0.0, 0.5, 1.0, 2.0, 4.0], value=1.0, label="noise_multiplier")
    tp_clip = mo.ui.dropdown([0.1, 0.5, 1.0, 5.0], value=1.0, label="max_grad_norm")
    tp_epochs = mo.ui.slider(1, 20, value=8, label="epochs", show_value=True)
    tp_batch = mo.ui.dropdown([10, 25, 50, 100], value=25, label="expected batch size")
    tp_accountant = mo.ui.dropdown(["rdp", "gdp", "prv"], value="rdp", label="accountant")
    tp_button = gui.run_button("Train privately")
    mo.hstack([tp_noise, tp_clip, tp_epochs, tp_batch, tp_accountant, tp_button], justify="start")
    return tp_accountant, tp_batch, tp_button, tp_clip, tp_epochs, tp_noise


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    tb,
    topic,
    tp_accountant,
    tp_batch,
    tp_button,
    tp_clip,
    tp_epochs,
    tp_noise,
    viz,
):
    def _render(records):
        _steps = [r.step for r in records]
        return gui.demo(
            topic.train_private,
            mo.vstack(
                [
                    mo.hstack(
                        [
                            gui.figure(
                                viz.eco_interpret.multi_line(
                                    {"validation accuracy": [r.val_accuracy for r in records]},
                                    x=_steps,
                                    xlabel="step",
                                    markers=False,
                                )
                            ),
                            gui.figure(
                                viz.eco_interpret.multi_line(
                                    {
                                        f"epsilon (delta={topic.DELTA})": [
                                            r.epsilon for r in records
                                        ]
                                    },
                                    x=_steps,
                                    xlabel="step",
                                    markers=False,
                                )
                            ),
                        ]
                    ),
                    gui.figure(
                        viz.eco_interpret.histogram(
                            {"batch sizes": [r.batch_size for r in records]},
                            bins=20,
                            xlabel="examples in the batch (Poisson sampling)",
                        )
                    ),
                ]
            ),
            note=(
                "Epsilon only grows: every step spends privacy. With noise_multiplier 0 it is "
                "infinite (not drawn). Logged to TensorBoard under runs/opacus-01."
            ),
        )

    if tp_button.value:
        _writer = tb.make_writer(topic.TOPIC.id)
        try:
            _steps = gui.run(
                topic.train_private,
                noise_multiplier=tp_noise.value,
                max_grad_norm=tp_clip.value,
                epochs=tp_epochs.value,
                batch_size=tp_batch.value,
                accountant=tp_accountant.value,
                writer=_writer,
            )
            if isinstance(_steps, Unavailable):
                raise _steps
            gui.live(_steps, _render, every=20)
        except Unavailable as _err:
            mo.output.replace(gui.demo(topic.train_private, _err))
        finally:
            _writer.close()
    else:
        mo.output.replace(
            gui.demo(topic.train_private, mo.md("*Press **Train privately** to run this demo.*"))
        )


@app.cell
def _(gui, mo):
    pu_epochs = mo.ui.slider(2, 16, value=8, label="epochs", show_value=True)
    pu_button = gui.run_button("Run the sweep (about ten seconds)")
    mo.hstack([pu_epochs, pu_button], justify="start", gap=2)
    return pu_button, pu_epochs


@app.cell
def _(Unavailable, gui, math, mo, pu_button, pu_epochs, topic, viz):
    if pu_button.value:
        _p = gui.run(topic.privacy_utility, epochs=pu_epochs.value)
        if isinstance(_p, Unavailable):
            _out = _p
        else:
            _finite = [r for r in _p["rows"] if not math.isinf(r["epsilon"])]
            _refs = {
                (
                    "clipping only, no noise"
                    if r["noise multiplier"] == 0.0
                    else str(r["noise multiplier"])
                ): r["accuracy"]
                for r in _p["rows"]
                if math.isinf(r["epsilon"])
            }
            _out = mo.vstack(
                [
                    gui.figure(
                        viz.eco_interpret.privacy_utility(
                            [r["epsilon"] for r in _finite],
                            [r["accuracy"] for r in _finite],
                            [f"sigma={r['noise multiplier']}" for r in _finite],
                            references=_refs,
                        )
                    ),
                    gui.table(_p["rows"]),
                ]
            )
    else:
        _out = mo.md("*Press the button to train seven models.*")
    gui.demo(
        topic.privacy_utility,
        _out,
        note=(
            "The dashed lines have no finite epsilon: plain SGD, and clipping without noise. "
            "Single runs on a small dataset are noisy; the trend is the point."
        ),
    )


@app.cell
def _(gui, mo):
    te_eps = mo.ui.dropdown([0.5, 1.0, 2.0, 4.0, 8.0], value=2.0, label="target epsilon")
    te_epochs = mo.ui.slider(1, 10, value=4, label="epochs", show_value=True)
    te_button = gui.run_button("Solve and train")
    mo.hstack([te_eps, te_epochs, te_button], justify="start", gap=2)
    return te_button, te_epochs, te_eps


@app.cell
def _(gui, mo, te_button, te_epochs, te_eps, topic):
    if te_button.value:
        _out = gui.facts(
            gui.run(topic.with_target_epsilon, target_epsilon=te_eps.value, epochs=te_epochs.value)
        )
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(
        topic.with_target_epsilon,
        _out,
        note="The epsilon spent lands just under the target, within the bisection tolerance.",
    )


@app.cell
def _(mo):
    ck_steps = mo.ui.slider(1, 39, value=20, label="steps before saving", show_value=True)
    ck_steps
    return (ck_steps,)


@app.cell
def _(ck_steps, gui, topic):
    gui.demo(
        topic.checkpoint_roundtrip,
        gui.facts(gui.run(topic.checkpoint_roundtrip, steps=ck_steps.value)),
        note="The restored accountant reports the same epsilon as before saving.",
    )


if __name__ == "__main__":
    app.run()
