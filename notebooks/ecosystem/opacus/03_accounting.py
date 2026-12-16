import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="opacus/03 · Privacy accounting and schedulers",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.opacus import t03_accounting as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo):
    ev_noise = mo.ui.dropdown([0.6, 0.8, 1.0, 1.5, 2.0], value=1.0, label="noise_multiplier")
    ev_rate = mo.ui.dropdown([0.001, 0.004, 0.01, 0.05], value=0.01, label="sample rate")
    ev_steps = mo.ui.slider(200, 10000, step=200, value=2000, label="steps", show_value=True)
    ev_button = gui.run_button("Compute (PRV takes a second or two)")
    mo.hstack([ev_noise, ev_rate, ev_steps, ev_button], justify="start", gap=2)
    return ev_button, ev_noise, ev_rate, ev_steps


@app.cell
def _(
    Unavailable,
    ev_button,
    ev_noise,
    ev_rate,
    ev_steps,
    gui,
    mo,
    topic,
    viz,
):
    if ev_button.value:
        _e = gui.run(
            topic.epsilon_vs_steps,
            noise_multiplier=ev_noise.value,
            sample_rate=ev_rate.value,
            steps=ev_steps.value,
        )
        _out = (
            _e
            if isinstance(_e, Unavailable)
            else mo.vstack(
                [
                    gui.figure(
                        viz.eco_interpret.multi_line(
                            _e["epsilon"], x=_e["steps"], xlabel="steps", ylabel="epsilon"
                        )
                    ),
                    gui.table(_e["rows"]),
                ]
            )
        )
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(
        topic.epsilon_vs_steps,
        _out,
        note=(
            "Same steps, three numbers. Opacus itself warns that GDP accounting 'can "
            "underestimate privacy expenditure'; RDP is the safe, loose upper bound."
        ),
    )


@app.cell
def _(gui, mo):
    nt_eps = mo.ui.dropdown([0.5, 1.0, 2.0, 4.0, 8.0], value=2.0, label="target epsilon")
    nt_epochs = mo.ui.slider(1, 50, value=10, label="epochs", show_value=True)
    nt_button = gui.run_button("Solve")
    mo.hstack([nt_eps, nt_epochs, nt_button], justify="start", gap=2)
    return nt_button, nt_epochs, nt_eps


@app.cell
def _(Unavailable, gui, mo, nt_button, nt_epochs, nt_eps, topic):
    if nt_button.value:
        _n = gui.run(topic.noise_for_target, target_epsilon=nt_eps.value, epochs=nt_epochs.value)
        _out = (
            _n
            if isinstance(_n, Unavailable)
            else mo.vstack([gui.table(_n["rows"]), gui.facts({"steps": _n["steps"]})])
        )
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(topic.noise_for_target, _out)


@app.cell
def _(mo):
    dp_n = mo.ui.number(1000, 1000000, value=60000, label="dataset size")
    dp_batch = mo.ui.number(1, 4096, value=256, label="batch size")
    dp_sigma = mo.ui.number(0.3, 10.0, step=0.1, value=1.1, label="noise multiplier")
    dp_epochs = mo.ui.number(1, 200, value=60, label="epochs")
    mo.hstack([dp_n, dp_batch, dp_sigma, dp_epochs], justify="start", gap=2)
    return dp_batch, dp_epochs, dp_n, dp_sigma


@app.cell
def _(dp_batch, dp_epochs, dp_n, dp_sigma, gui, topic):
    gui.demo(
        topic.dp_sgd_privacy,
        gui.facts(
            gui.run(
                topic.dp_sgd_privacy,
                dataset_size=dp_n.value,
                batch_size=dp_batch.value,
                noise_multiplier=dp_sigma.value,
                epochs=dp_epochs.value,
            )
        ),
        note="The defaults are the setting of the DP-SGD paper's MNIST experiment.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.accountant_state, gui.facts(gui.run(topic.accountant_state)))


@app.cell
def _(gui, mo):
    sc_epochs = mo.ui.slider(5, 40, value=20, label="epochs", show_value=True)
    sc_gamma = mo.ui.slider(0.5, 1.2, step=0.05, value=0.9, label="gamma", show_value=True)
    sc_step = mo.ui.slider(1, 10, value=5, label="step_size", show_value=True)
    sc_button = gui.run_button("Compute")
    mo.hstack([sc_epochs, sc_gamma, sc_step, sc_button], justify="start", gap=2)
    return sc_button, sc_epochs, sc_gamma, sc_step


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    sc_button,
    sc_epochs,
    sc_gamma,
    sc_step,
    topic,
    viz,
):
    if sc_button.value:
        _s = gui.run(
            topic.schedules, epochs=sc_epochs.value, gamma=sc_gamma.value, step_size=sc_step.value
        )
        if isinstance(_s, Unavailable):
            _out = _s
        else:
            _x = _s["epochs"]
            _out = mo.vstack(
                [
                    mo.hstack(
                        [
                            gui.figure(
                                viz.eco_interpret.multi_line(
                                    _s["noise multiplier"],
                                    x=_x,
                                    xlabel="epoch",
                                    ylabel="noise multiplier",
                                    width=4.8,
                                )
                            ),
                            gui.figure(
                                viz.eco_interpret.multi_line(
                                    _s["epsilon"],
                                    x=_x,
                                    xlabel="epoch",
                                    ylabel="epsilon (RDP)",
                                    logy=True,
                                    width=4.8,
                                )
                            ),
                        ]
                    ),
                    gui.figure(
                        viz.eco_interpret.multi_line(
                            _s["max grad norm"], x=_x, xlabel="epoch", ylabel="max_grad_norm"
                        )
                    ),
                ]
            )
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(
        topic.schedules,
        _out,
        note="Decaying noise is cheap early and expensive late: epsilon grows faster and faster.",
    )


if __name__ == "__main__":
    app.run()
