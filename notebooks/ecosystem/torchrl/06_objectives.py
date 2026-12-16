import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchrl/06 · Objectives and value estimators",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchrl import t06_objectives as topic
    from torch_tour.env import Unavailable

    def shown(result, render):
        """Render a result, or pass an Unavailable on for gui.demo to explain."""
        return result if isinstance(result, Unavailable) else render(result)

    return gui, mo, shown, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    family = mo.ui.dropdown(
        ["all", "value-based", "on-policy", "off-policy actor-critic", "offline", "imitation"],
        value="all",
        label="family",
    )
    family
    return (family,)


@app.cell
def _(family, gui, shown, topic):
    gui.demo(
        topic.loss_gallery,
        shown(
            gui.run(topic.loss_gallery),
            lambda r: gui.table([row for row in r if family.value in ("all", row["family"])]),
        ),
        note="The networks each loss needs are built by the small helpers above `_builders` in "
        "the topic module. CrossQ has no target network by design: the method drops target "
        "networks and relies on batch normalization in the critic (omitted in this small critic).",
    )


@app.cell
def _(mo):
    ve_gamma = mo.ui.slider(0.5, 0.999, step=0.01, value=0.9, label="gamma", show_value=True)
    ve_lmbda = mo.ui.slider(0.0, 1.0, step=0.05, value=0.9, label="lambda", show_value=True)
    ve_len = mo.ui.slider(5, 40, value=15, label="episode length", show_value=True)
    mo.hstack([ve_gamma, ve_lmbda, ve_len], justify="start", gap=2)
    return ve_gamma, ve_len, ve_lmbda


@app.cell
def _(gui, mo, shown, topic, ve_gamma, ve_len, ve_lmbda, viz):
    _r = gui.run(
        topic.value_estimators, gamma=ve_gamma.value, lmbda=ve_lmbda.value, max_steps=ve_len.value
    )
    gui.demo(
        topic.value_estimators,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    gui.figure(
                        viz.eco_rl.advantage_panels(
                            r["reward"], r["done"], r["advantages"], title="advantage per step"
                        )
                    ),
                    gui.facts(
                        {
                            k: v
                            for k, v in r.items()
                            if k not in ("reward", "done", "advantages", "value targets")
                        }
                    ),
                ]
            ),
        ),
        note="lambda = 0 makes TD(lambda) equal TD(0) and lambda = 1 equals TD(1). The critic is "
        "untrained, so TD(0) mostly reflects its random predictions; TD(1) ignores it except at "
        "the truncation, where it bootstraps.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.loss_value_estimator, gui.facts(gui.run(topic.loss_value_estimator)))


@app.cell
def _(mo):
    tu_eps = mo.ui.slider(
        0.5, 0.995, step=0.005, value=0.9, label="SoftUpdate eps", show_value=True
    )
    tu_interval = mo.ui.slider(1, 10, value=3, label="HardUpdate interval", show_value=True)
    mo.hstack([tu_eps, tu_interval], justify="start", gap=2)
    return tu_eps, tu_interval


@app.cell
def _(gui, shown, topic, tu_eps, tu_interval, viz):
    _r = gui.run(topic.target_updates, eps=tu_eps.value, interval=tu_interval.value, steps=20)
    gui.demo(
        topic.target_updates,
        shown(
            _r,
            lambda r: gui.figure(
                viz.line_chart(
                    r,
                    x=list(range(21)),
                    xlabel="updater.step() calls",
                    ylabel="mean |online - target|",
                    title="gap after the online weights jump by 1",
                )
            ),
        ),
    )


if __name__ == "__main__":
    app.run()
