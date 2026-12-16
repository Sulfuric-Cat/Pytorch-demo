import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchrl/03 · Modules: actors, values, distributions, exploration",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchrl import t03_modules as topic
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
    net_width = mo.ui.slider(8, 128, step=8, value=32, label="width", show_value=True)
    net_depth = mo.ui.slider(1, 4, value=2, label="depth", show_value=True)
    net_image = mo.ui.slider(16, 64, step=8, value=32, label="image size", show_value=True)
    mo.hstack([net_width, net_depth, net_image], justify="start", gap=2)
    return net_depth, net_image, net_width


@app.cell
def _(gui, net_depth, net_image, net_width, topic):
    gui.demo(
        topic.networks,
        gui.table(
            gui.run(
                topic.networks, width=net_width.value, depth=net_depth.value, image=net_image.value
            )
        ),
        note="ConvNet's output size grows with the image (it flattens the feature maps), "
        "which is why the lazy layers after it are convenient.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.actors_and_critics,
        gui.table(gui.run(topic.actors_and_critics)),
        note="`gaussian_actor` in the topic module is the continuous policy reused by the "
        "PPO and SAC topics.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.exploration_types, gui.facts(gui.run(topic.exploration_types)))


@app.cell
def _(mo):
    dist_loc = mo.ui.slider(-3.0, 3.0, step=0.1, value=0.8, label="loc", show_value=True)
    dist_scale = mo.ui.slider(0.1, 3.0, step=0.1, value=0.6, label="scale", show_value=True)
    mo.hstack([dist_loc, dist_scale], justify="start", gap=2)
    return dist_loc, dist_scale


@app.cell
def _(dist_loc, dist_scale, gui, mo, shown, topic, viz):
    _r = gui.run(topic.distributions, loc=dist_loc.value, scale=dist_scale.value)
    gui.demo(
        topic.distributions,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    gui.figure(
                        viz.eco_rl.histograms(
                            {k: v for k, v in r["samples"].items() if k != "IndependentNormal"},
                            xlim=(-3.0, 3.0),
                            bounds=(-1.0, 1.0),
                            title="samples (dashed: action bounds)",
                        )
                    ),
                    gui.facts({k: v for k, v in r.items() if k != "samples"}),
                ]
            ),
        ),
        note="Push loc toward 3 or scale toward 3: TanhNormal piles up just inside the "
        "bounds, TruncatedNormal spreads over them, the plain Normal leaves them.",
    )


@app.cell
def _(mo):
    sched_steps = mo.ui.slider(
        50, 1000, step=50, value=300, label="calls to .step()", show_value=True
    )
    sched_anneal = mo.ui.slider(
        10, 1000, step=10, value=200, label="annealing_num_steps", show_value=True
    )
    mo.hstack([sched_steps, sched_anneal], justify="start", gap=2)
    return sched_anneal, sched_steps


@app.cell
def _(gui, sched_anneal, sched_steps, shown, topic, viz):
    _r = gui.run(topic.exploration_schedules, steps=sched_steps.value, annealing=sched_anneal.value)
    gui.demo(
        topic.exploration_schedules,
        shown(
            _r,
            lambda r: gui.figure(
                viz.eco_rl.series_panels(
                    {
                        "EGreedyModule": {
                            "eps": r["EGreedyModule eps"],
                            "share of non-greedy actions": r["share of non-greedy actions"],
                        },
                        "AdditiveGaussianModule": {
                            "sigma": r["AdditiveGaussianModule sigma"],
                            "noise": r["Gaussian noise added to action 0"],
                        },
                        "OrnsteinUhlenbeckProcessModule": {
                            "eps": r["OrnsteinUhlenbeck eps"],
                            "noise": r["OrnsteinUhlenbeck noise (resets every 100 steps)"],
                        },
                    },
                    xlabel="calls to .step()",
                    panel_height=2.0,
                )
            ),
        ),
        note="The share of non-greedy actions is about 3/4 of eps: a random action has a "
        "1 in 4 chance of matching the greedy one. OU noise is correlated in time and restarts "
        "at each `is_init`.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.shared_trunk,
        gui.facts(gui.run(topic.shared_trunk)),
        note="Joint parameters = policy + value - trunk: the trunk is counted once.",
    )


@app.cell
def _(mo):
    rnn_steps = mo.ui.slider(6, 40, value=15, label="rollout steps", show_value=True)
    rnn_episode = mo.ui.slider(2, 20, value=6, label="episode length", show_value=True)
    mo.hstack([rnn_steps, rnn_episode], justify="start", gap=2)
    return rnn_episode, rnn_steps


@app.cell
def _(gui, mo, rnn_episode, rnn_steps, shown, topic, viz):
    _r = gui.run(topic.recurrent_policy, steps=rnn_steps.value, max_steps=rnn_episode.value)
    gui.demo(
        topic.recurrent_policy,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    gui.figure(
                        viz.eco_rl.series_panels(
                            {
                                "LSTM hidden state (unit 0)": {
                                    "h": r["hidden state h (first unit)"]
                                },
                                "is_init": {"is_init": r["is_init"]},
                            },
                            markers=[i for i, v in enumerate(r["is_init"].tolist()) if v and i],
                        )
                    ),
                    gui.facts(
                        {
                            k: v
                            for k, v in r.items()
                            if k not in ("hidden state h (first unit)", "is_init")
                        }
                    ),
                ]
            ),
        ),
        note="The hidden state restarts from zero at each `is_init` (dashed), so episodes "
        "never leak memory into each other.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.noisy_layers, gui.facts(gui.run(topic.noisy_layers)))


if __name__ == "__main__":
    app.run()
