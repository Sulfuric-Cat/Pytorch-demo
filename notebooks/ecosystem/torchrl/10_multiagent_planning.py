import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchrl/10 · Multi-agent, planning and model-based tools",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchrl import t10_multiagent_planning as topic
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
    layout_agents = mo.ui.slider(2, 6, value=3, label="agents", show_value=True)
    layout_agents
    return (layout_agents,)


@app.cell
def _(gui, layout_agents, topic):
    gui.demo(
        topic.marl_layout,
        gui.facts(gui.run(topic.marl_layout, n_agents=layout_agents.value)),
        note="`_make_gather_class` in the topic module is the multi-agent env: specs with an "
        "`agents` group of shape (n_agents,), done flags at the root.",
    )


@app.cell
def _(mo):
    net_agents = mo.ui.slider(2, 6, value=3, label="agents", show_value=True)
    net_hidden = mo.ui.slider(8, 128, step=8, value=32, label="hidden units", show_value=True)
    mo.hstack([net_agents, net_hidden], justify="start", gap=2)
    return net_agents, net_hidden


@app.cell
def _(gui, net_agents, net_hidden, topic):
    gui.demo(
        topic.multiagent_networks,
        gui.table(
            gui.run(topic.multiagent_networks, n_agents=net_agents.value, hidden=net_hidden.value)
        ),
        note="Separate parameters multiply the count by the number of agents; centralization "
        "widens the first layer to take every agent's input.",
    )


@app.cell
def _(gui, mo):
    ma_alg = mo.ui.dropdown(["MAPPO", "IPPO"], value="MAPPO", label="algorithm")
    ma_agents = mo.ui.slider(2, 5, value=3, label="agents", show_value=True)
    ma_iters = mo.ui.slider(5, 60, step=5, value=25, label="iterations", show_value=True)
    ma_button = gui.run_button("Train")
    mo.hstack([ma_alg, ma_agents, ma_iters, ma_button], justify="start", gap=2)
    return ma_agents, ma_alg, ma_button, ma_iters


@app.cell
def _(gui, ma_agents, ma_alg, ma_button, ma_iters, mo, topic, viz):
    def _render(records):
        _panels = {
            "team reward per step": {"reward": [r["team reward per step"] for r in records]},
            "losses": {
                "objective": [r["loss_objective"] for r in records],
                "critic": [r["loss_critic"] for r in records],
            },
            "policy entropy": {"entropy": [r["entropy"] for r in records]},
        }
        return gui.demo(
            topic.train_marl_ppo,
            mo.vstack(
                [
                    gui.figure(viz.eco_rl.series_panels(_panels, xlabel="iteration")),
                    gui.facts(records[-1]),
                ]
            ),
            note="The best possible team reward is 1 per step (everyone on the goal). Run "
            "both algorithms: on a task this small the centralized critic mostly speeds things up.",
        )

    if ma_button.value:
        gui.live(
            topic.train_marl_ppo(
                algorithm=ma_alg.value, n_agents=ma_agents.value, iterations=ma_iters.value
            ),
            _render,
            every=1,
        )
    else:
        mo.output.replace(
            gui.demo(topic.train_marl_ppo, mo.md("*Press **Train** to run this demo.*"))
        )


@app.cell
def _(gui, mo, shown, topic):
    _r = gui.run(topic.value_mixers)
    gui.demo(
        topic.value_mixers,
        shown(
            _r,
            lambda r: mo.vstack(
                [gui.facts({"mixer": name} | values) for name, values in r.items()]
            ),
        ),
        note="VDN's team Q equals the sum of the agent Qs exactly (and has no parameters); "
        "QMIX's is a learned, state-dependent monotonic mix.",
    )


@app.cell
def _(gui, mo):
    plan_kind = mo.ui.dropdown(["CEM", "MPPI"], value="CEM", label="planner")
    plan_horizon = mo.ui.slider(2, 20, value=10, label="horizon", show_value=True)
    plan_candidates = mo.ui.dropdown([16, 64, 256], value=64, label="candidates")
    plan_button = gui.run_button("Plan")
    mo.hstack([plan_kind, plan_horizon, plan_candidates, plan_button], justify="start", gap=2)
    return plan_button, plan_candidates, plan_horizon, plan_kind


@app.cell
def _(
    gui,
    mo,
    plan_button,
    plan_candidates,
    plan_horizon,
    plan_kind,
    shown,
    topic,
    viz,
):
    def _render(r):
        return mo.vstack(
            [
                gui.figure(
                    viz.eco_rl.paths_2d(
                        r["paths"],
                        title="point mass from the same start",
                        limit=1.5,
                        labels=r["policies"],
                    )
                ),
                gui.table([{"policy": n} | v for n, v in r["results"].items()]),
            ]
        )

    gui.demo(
        topic.planners,
        shown(
            gui.run(
                topic.planners,
                planner=plan_kind.value,
                horizon=plan_horizon.value,
                candidates=plan_candidates.value,
            ),
            _render,
        )
        if plan_button.value
        else mo.md("*Press the button to run this demo.*"),
        note="`make_model_env` builds the ModelBasedEnvBase the planner imagines in. A horizon "
        "of 2 is too short-sighted to brake in time; try it.",
    )


@app.cell
def _(mo):
    mcts_c = mo.ui.slider(
        0.0, 5.0, step=0.1, value=1.4, label="exploration constant c", show_value=True
    )
    mcts_c
    return (mcts_c,)


@app.cell
def _(gui, mcts_c, mo, shown, topic, viz):
    _r = gui.run(topic.mcts_scores, c=mcts_c.value)
    gui.demo(
        topic.mcts_scores,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    gui.figure(
                        viz.eco_rl.bar_groups(
                            {
                                f"child {i}": {
                                    "mean value": float(r["mean value (win_count / visits)"][i]),
                                    "UCB": float(r["UCBScore"][i]),
                                    "PUCT": float(r["PUCTScore"][i]),
                                }
                                for i in range(4)
                            },
                            ylabel="score",
                        )
                    ),
                    gui.facts(r),
                ]
            ),
        ),
        note="Children were visited 5, 10, 1 and 2 times with priors 0.1 to 0.4. With c = 0 "
        "both scores pick the best mean value; raise c and rarely visited children win.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.dreamer_modules, gui.facts(gui.run(topic.dreamer_modules)))


@app.cell
def _(gui, topic):
    gui.demo(topic.decision_transformer, gui.facts(gui.run(topic.decision_transformer)))


if __name__ == "__main__":
    app.run()
