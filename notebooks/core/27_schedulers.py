import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/27 · LR schedulers and weight averaging",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, tb, viz
    from torch_tour.core import t27_schedulers as topic

    return gui, mo, tb, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    steps = mo.ui.slider(40, 300, step=10, value=100, label="steps", show_value=True)
    base_lr = mo.ui.slider(0.01, 1.0, step=0.01, value=0.1, label="base lr", show_value=True)
    step_size = mo.ui.slider(5, 100, step=5, value=25, label="step_size", show_value=True)
    gamma = mo.ui.slider(0.1, 0.95, step=0.05, value=0.5, label="gamma", show_value=True)
    warmup = mo.ui.slider(1, 40, value=10, label="warmup steps", show_value=True)
    cycle = mo.ui.slider(10, 100, step=2, value=30, label="cycle length", show_value=True)
    power = mo.ui.slider(0.5, 4.0, step=0.5, value=2.0, label="polynomial power", show_value=True)
    mo.vstack(
        [
            mo.hstack([steps, base_lr, step_size, gamma], justify="start", gap=2),
            mo.hstack([warmup, cycle, power], justify="start", gap=2),
        ]
    )
    return base_lr, cycle, gamma, power, step_size, steps, warmup


@app.cell
def _(base_lr, cycle, gamma, gui, power, step_size, steps, topic, viz, warmup):
    _curves = gui.run(
        topic.scheduler_gallery,
        steps=steps.value,
        base_lr=base_lr.value,
        step_size=step_size.value,
        gamma=gamma.value,
        warmup=warmup.value,
        cycle=cycle.value,
        power=power.value,
    )
    gui.demo(
        topic.scheduler_gallery,
        gui.figure(
            viz.training.curve_panels(
                {name: {"lr": values} for name, values in _curves.items()},
                columns=3,
                panel_height=1.7,
            )
        ),
        note=(
            "Learning rate against step, one panel per scheduler. *gamma* and *step_size* drive "
            "the decaying ones, *warmup* the ramps, *cycle length* the cyclic ones."
        ),
    )


@app.cell
def _(mo):
    wc_steps = mo.ui.slider(40, 300, step=10, value=100, label="steps", show_value=True)
    wc_warmup = mo.ui.slider(2, 60, value=10, label="warmup steps", show_value=True)
    wc_eta = mo.ui.slider(0.0, 0.05, step=0.005, value=0.0, label="eta_min", show_value=True)
    mo.hstack([wc_steps, wc_warmup, wc_eta], justify="start", gap=2)
    return wc_eta, wc_steps, wc_warmup


@app.cell
def _(gui, mo, topic, viz, wc_eta, wc_steps, wc_warmup):
    _w = gui.run(
        topic.warmup_cosine,
        steps=wc_steps.value,
        warmup=min(wc_warmup.value, wc_steps.value - 1),
        eta_min=wc_eta.value,
    )
    gui.demo(
        topic.warmup_cosine,
        mo.vstack(
            [
                gui.figure(viz.training.curves(_w["curves"], ylabel="lr", width=6.4)),
                gui.facts({k: v for k, v in _w.items() if k != "curves"}),
            ]
        ),
        note=(
            "SequentialLR reproduces the closed form. ChainedScheduler never reaches the full "
            "learning rate, because its cosine has been decaying since step 0: lengthen the "
            "warmup to see the gap grow."
        ),
    )


@app.cell
def _(mo):
    patience = mo.ui.slider(0, 15, value=5, label="patience", show_value=True)
    factor = mo.ui.slider(0.1, 0.9, step=0.1, value=0.5, label="factor", show_value=True)
    cooldown = mo.ui.slider(0, 15, value=0, label="cooldown", show_value=True)
    metric_noise = mo.ui.slider(0.0, 0.05, step=0.005, value=0.01, label="noise", show_value=True)
    mo.hstack([patience, factor, cooldown, metric_noise], justify="start", gap=2)
    return cooldown, factor, metric_noise, patience


@app.cell
def _(cooldown, factor, gui, metric_noise, mo, patience, topic, viz):
    _p = gui.run(
        topic.plateau,
        patience=patience.value,
        factor=factor.value,
        cooldown=cooldown.value,
        noise=metric_noise.value,
    )
    gui.demo(
        topic.plateau,
        mo.vstack(
            [
                gui.figure(
                    viz.training.curve_panels(
                        {
                            "validation loss (the metric)": {"loss": _p["validation loss"]},
                            "learning rate": {"lr": _p["lr"]},
                        },
                        columns=1,
                        log=["learning rate"],
                        panel_height=2.0,
                    )
                ),
                gui.facts({k: v for k, v in _p.items() if k not in ("lr", "validation loss")}),
            ]
        ),
        note=(
            "Each cut follows a stretch where the loss stopped improving. More noise makes the "
            "loss set new records by luck, which delays the cuts."
        ),
    )


@app.cell
def _(mo):
    max_lr = mo.ui.slider(0.01, 1.0, step=0.01, value=0.1, label="max_lr", show_value=True)
    pct_start = mo.ui.slider(0.05, 0.9, step=0.05, value=0.3, label="pct_start", show_value=True)
    three_phase = mo.ui.switch(value=False, label="three_phase")
    mo.hstack([max_lr, pct_start, three_phase], justify="start", gap=2)
    return max_lr, pct_start, three_phase


@app.cell
def _(gui, max_lr, pct_start, three_phase, topic, viz):
    _m = gui.run(
        topic.momentum_cycling,
        max_lr=max_lr.value,
        pct_start=pct_start.value,
        three_phase=three_phase.value,
    )
    _panels = {}
    for _name, _series in _m.items():
        _panels[f"{_name} · lr"] = {"lr": _series["lr"]}
        _panels[f"{_name} · momentum"] = {"momentum": _series["momentum"]}
    gui.demo(
        topic.momentum_cycling,
        gui.figure(viz.training.curve_panels(_panels, columns=2, panel_height=1.8)),
        note="Left: learning rate. Right: momentum (beta1 for Adam). They move in opposition.",
    )


@app.cell
def _(gui, mo, topic, viz):
    _o = gui.run(topic.step_order)
    _stairs = ("stepped once per epoch", "stepped once per batch")
    gui.demo(
        topic.step_order,
        mo.vstack(
            [
                gui.facts({k: v for k, v in _o.items() if k not in _stairs}),
                gui.figure(
                    viz.training.curves(
                        {k: _o[k] for k in _stairs},
                        xlabel="batch",
                        ylabel="lr",
                        width=5.6,
                        height=2.8,
                    )
                ),
            ]
        ),
        note="The same cosine over four epochs of five batches, stepped at two different rates.",
    )


@app.cell
def _(mo):
    stop_at = mo.ui.slider(1, 19, value=7, label="checkpoint at step", show_value=True)
    stop_at
    return (stop_at,)


@app.cell
def _(gui, mo, stop_at, topic, viz):
    _r = gui.run(topic.state_and_resume, stop_at=stop_at.value)
    gui.demo(
        topic.state_and_resume,
        mo.vstack(
            [
                gui.figure(
                    viz.training.curves(
                        _r["curves"],
                        ylabel="lr",
                        marks={"checkpoint": [stop_at.value]},
                        width=5.8,
                        height=3.0,
                    )
                ),
                gui.facts({k: v for k, v in _r.items() if k != "curves"}),
            ]
        ),
        note=(
            "The resumed curve lies exactly on the uninterrupted one. Forgetting the scheduler's "
            "state restarts the cosine from the checkpoint's learning rate."
        ),
    )


@app.cell
def _(gui, topic, viz):
    _g = gui.run(topic.per_group_schedules)
    gui.demo(
        topic.per_group_schedules,
        gui.figure(viz.training.curve_panels(_g, columns=1, log=list(_g), panel_height=2.0)),
        note=(
            "Log scale, so a constant factor between the groups shows as a constant gap. The "
            "frozen backbone has lr 0 at first, which a log axis cannot draw: its line starts late."
        ),
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.named_parameter_state, gui.facts(gui.run(topic.named_parameter_state)))


@app.cell
def _(mo):
    decay = mo.ui.slider(0.0, 0.99, step=0.01, value=0.9, label="EMA decay", show_value=True)
    decay
    return (decay,)


@app.cell
def _(decay, gui, mo, topic):
    _a = gui.run(topic.averaging_functions, decay=decay.value)
    gui.demo(
        topic.averaging_functions,
        mo.vstack(
            [
                gui.table(
                    [
                        {"average": name}
                        | {
                            f"after {int(w)}": v
                            for w, v in zip(_a["weights shown"], values, strict=True)
                        }
                        for name, values in _a["history"].items()
                    ]
                ),
                gui.facts({k: v for k, v in _a.items() if k != "history"}),
            ]
        ),
        note="With decay 0 the EMA is just the latest weight; close to 1 it barely moves.",
    )


@app.cell
def _(gui, mo):
    swa_steps = mo.ui.slider(100, 600, step=50, value=300, label="steps", show_value=True)
    swa_start = mo.ui.slider(0.1, 0.9, step=0.1, value=0.5, label="SWA starts at", show_value=True)
    swa_lr = mo.ui.slider(0.05, 1.0, step=0.05, value=0.5, label="lr", show_value=True)
    ema_decay = mo.ui.slider(0.5, 0.99, step=0.01, value=0.95, label="EMA decay", show_value=True)
    swa_batch = mo.ui.dropdown([4, 16, 64, 200], value=16, label="batch size")
    # A few hundred optimizer steps with three evaluations each: behind a button.
    swa_button = gui.run_button("Train")
    mo.hstack([swa_steps, swa_start, swa_lr, ema_decay, swa_batch, swa_button], justify="start")
    return ema_decay, swa_batch, swa_button, swa_lr, swa_start, swa_steps


@app.cell
def _(
    ema_decay,
    gui,
    mo,
    swa_batch,
    swa_button,
    swa_lr,
    swa_start,
    swa_steps,
    tb,
    topic,
    viz,
):
    def _render(records):
        _names = [n for n in ("raw", "SWA", "EMA") if any(n in r.val_loss for r in records)]
        _loss = {n: [r.val_loss.get(n, float("nan")) for r in records] for n in _names}
        _parts = [
            gui.figure(
                viz.training.curve_panels(
                    {"validation loss": _loss, "learning rate": {"lr": [r.lr for r in records]}},
                    columns=2,
                    sharex=True,
                )
            )
        ]
        if any("SWA" in r.weights for r in records[:-2]):
            _parts.append(
                gui.figure(
                    viz.training.trajectory_2d(
                        topic.project_weights(records),
                        title="weights during the averaging phase, projected on 2 directions",
                        xlabel="first principal direction of the raw weights",
                        ylabel="second",
                    )
                )
            )
        _parts.append(gui.table(topic.summarize_averaging(records)))
        return gui.demo(
            topic.swa_training,
            mo.vstack(_parts),
            note=(
                "The raw model's validation loss jitters from step to step; the averaged models "
                "follow smooth curves. In the projection the raw weights wander around a cloud "
                "and the averages settle inside it. Logged to TensorBoard under `runs/core-27`."
            ),
        )

    if swa_button.value:
        _writer = tb.make_writer(topic.TOPIC.id)
        gui.live(
            topic.swa_training(
                steps=swa_steps.value,
                swa_start=int(swa_steps.value * swa_start.value),
                lr=swa_lr.value,
                swa_lr=swa_lr.value * 0.4,
                ema_decay=ema_decay.value,
                batch_size=swa_batch.value,
                writer=_writer,
            ),
            _render,
            every=25,
        )
        _writer.close()
    else:
        mo.output.replace(
            gui.demo(topic.swa_training, mo.md("*Press **Train** to run this demo.*"))
        )


@app.cell
def _(mo):
    bn_lr = mo.ui.slider(0.05, 1.0, step=0.05, value=0.5, label="lr", show_value=True)
    bn_lr
    return (bn_lr,)


@app.cell
def _(bn_lr, gui, topic):
    gui.demo(
        topic.update_bn_effect,
        gui.facts(gui.run(topic.update_bn_effect, lr=bn_lr.value)),
        note=(
            "The two *statistics* rows are the point: before `update_bn` the stored statistics "
            "are off, afterwards they match the averaged weights to rounding error. A higher lr "
            "moves the last model further from the average and enlarges the mismatch."
        ),
    )


if __name__ == "__main__":
    app.run()
