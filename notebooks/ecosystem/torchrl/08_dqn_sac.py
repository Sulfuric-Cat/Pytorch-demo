import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchrl/08 · DQN and SAC from start to finish",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, tb, viz
    from torch_tour.ecosystem.torchrl import t08_dqn_sac as topic

    return gui, mo, tb, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo):
    dqn_size = mo.ui.slider(4, 7, value=5, label="grid size", show_value=True)
    dqn_frames = mo.ui.dropdown(
        [2_000, 5_000, 10_000, 20_000, 40_000], value=10_000, label="total frames"
    )
    dqn_target = mo.ui.dropdown(["soft", "hard"], value="soft", label="target update")
    dqn_double = mo.ui.switch(value=False, label="double DQN")
    dqn_gamma = mo.ui.slider(0.5, 0.99, step=0.01, value=0.95, label="gamma", show_value=True)
    dqn_button = gui.run_button("Train DQN")
    mo.vstack(
        [
            mo.hstack([dqn_size, dqn_frames, dqn_target], justify="start", gap=2),
            mo.hstack([dqn_double, dqn_gamma, dqn_button], justify="start", gap=2),
        ]
    )
    return dqn_button, dqn_double, dqn_frames, dqn_gamma, dqn_size, dqn_target


@app.cell
def _(
    dqn_button,
    dqn_double,
    dqn_frames,
    dqn_gamma,
    dqn_size,
    dqn_target,
    gui,
    mo,
    tb,
    topic,
    viz,
):
    def _render(records):
        _panels = {
            "training episode return": {"return": [r.episode_return for r in records]},
            "TD loss": {"loss": [r.loss for r in records]},
            "epsilon": {"eps": [r.exploration for r in records]},
            "mean Q of sampled actions": {"Q": [r.q_mean for r in records]},
        }
        _parts = [
            gui.figure(
                viz.eco_rl.series_panels(_panels, columns=2, xlabel="iteration (200 frames)")
            )
        ]
        _last = next((r for r in reversed(records) if r.q_map is not None), None)
        if _last is not None:
            _walls = topic.make_grid_world(size=dqn_size.value).walls
            _parts.append(
                gui.figure(
                    viz.eco_rl.grid_values(
                        _last.q_map,
                        _walls,
                        arrows=_last.greedy,
                        title=f"max Q and greedy action, iteration {_last.iteration}",
                    )
                )
            )
        _parts.append(gui.facts(topic.summarize(records)))
        return gui.demo(
            topic.train_dqn,
            mo.vstack(_parts),
            note="The best possible return here is 1 - 0.04 x (steps - 1): 0.72 on the 5 x 5 "
            "grid. Arrows show the greedy action per cell; once trained they lead around the "
            "wall. Logged to TensorBoard under `runs/torchrl-08`.",
        )

    if dqn_button.value:
        gui.live(
            topic.train_dqn(
                size=dqn_size.value,
                total_frames=dqn_frames.value,
                target_update=dqn_target.value,
                double_dqn=dqn_double.value,
                gamma=dqn_gamma.value,
                writer=tb.make_writer(topic.TOPIC.id, run=None),
            ),
            _render,
            every=5,
        )
    else:
        mo.output.replace(
            gui.demo(topic.train_dqn, mo.md("*Press **Train DQN** to run this demo.*"))
        )


@app.cell
def _(gui, mo):
    sac_task = mo.ui.dropdown(["point-mass", "pendulum"], value="point-mass", label="task")
    sac_frames = mo.ui.dropdown(
        [2_000, 5_000, 8_000, 20_000, 50_000], value=8_000, label="total frames"
    )
    sac_alpha = mo.ui.dropdown([0.05, 0.2, 1.0], value=0.2, label="initial alpha")
    sac_updates = mo.ui.slider(
        5, 100, step=5, value=25, label="updates per 100 frames", show_value=True
    )
    sac_button = gui.run_button("Train SAC")
    mo.hstack([sac_task, sac_frames, sac_alpha, sac_updates, sac_button], justify="start", gap=2)
    return sac_alpha, sac_button, sac_frames, sac_task, sac_updates


@app.cell
def _(
    gui,
    mo,
    sac_alpha,
    sac_button,
    sac_frames,
    sac_task,
    sac_updates,
    tb,
    topic,
    viz,
):
    def _render(records):
        _panels = {
            "training episode return": {"return": [r.episode_return for r in records]},
            "losses": {
                "critic": [r.loss for r in records],
                "actor": [r.loss_actor for r in records],
            },
            "temperature alpha": {"alpha": [r.exploration for r in records]},
            "soft value the actor reaches (-loss_actor)": {"Q": [r.q_mean for r in records]},
        }
        _parts = [
            gui.figure(
                viz.eco_rl.series_panels(_panels, columns=2, xlabel="iteration (100 frames)")
            )
        ]
        _last = next((r for r in reversed(records) if r.eval_path is not None), None)
        if _last is not None:
            _parts.append(
                gui.figure(
                    viz.eco_rl.paths_2d(
                        _last.eval_path.unsqueeze(0),
                        title=f"deterministic evaluation, iteration {_last.iteration}",
                        limit=1.5,
                        labels=["policy"],
                    )
                )
            )
        _parts.append(gui.facts(topic.summarize(records)))
        return gui.demo(
            topic.train_sac,
            mo.vstack(_parts),
            note="Nothing is learned during the first 1000 random frames. Compare with PPO "
            "(torchrl/07): SAC reaches a similar return with far fewer frames, but more "
            "gradient steps per frame.",
        )

    if sac_button.value:
        gui.live(
            topic.train_sac(
                task=sac_task.value,
                total_frames=sac_frames.value,
                alpha_init=sac_alpha.value,
                updates_per_batch=sac_updates.value,
                writer=tb.make_writer(topic.TOPIC.id),
            ),
            _render,
            every=5,
        )
    else:
        mo.output.replace(
            gui.demo(topic.train_sac, mo.md("*Press **Train SAC** to run this demo.*"))
        )


if __name__ == "__main__":
    app.run()
