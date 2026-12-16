import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="torchrl/01 · Specs and environments")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchrl import t01_envs_specs as topic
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
    gallery_seed = mo.ui.slider(0, 20, value=0, label="seed", show_value=True)
    gallery_seed
    return (gallery_seed,)


@app.cell
def _(gallery_seed, gui, topic):
    gui.demo(
        topic.spec_gallery,
        gui.table(gui.run(topic.spec_gallery, seed=gallery_seed.value)),
        note="`Bounded` and `Unbounded` build a subclass that records the domain: "
        "`BoundedContinuous` for floats, `BoundedDiscrete` for integers. Change the seed to "
        "draw new samples; `is_in` stays true because `rand` only draws legal values.",
    )


@app.cell
def _(mo):
    raw_value = mo.ui.slider(-5.0, 5.0, step=0.5, value=3.5, label="raw value", show_value=True)
    raw_value
    return (raw_value,)


@app.cell
def _(gui, raw_value, topic):
    gui.demo(
        topic.spec_operations,
        gui.facts(gui.run(topic.spec_operations, value=raw_value.value)),
        note="Move the raw value inside [-2, 2] and `is_in` becomes true and `project` "
        "changes nothing.",
    )


@app.cell
def _(mo):
    grid_size = mo.ui.slider(4, 8, value=5, label="grid size", show_value=True)
    grid_episodes = mo.ui.slider(5, 100, step=5, value=20, label="episodes", show_value=True)
    grid_steps = mo.ui.slider(20, 200, step=20, value=100, label="max steps", show_value=True)
    mo.hstack([grid_size, grid_episodes, grid_steps], justify="start", gap=2)
    return grid_episodes, grid_size, grid_steps


@app.cell
def _(grid_episodes, grid_size, grid_steps, gui, mo, shown, topic, viz):
    _r = gui.run(
        topic.grid_world_env,
        size=grid_size.value,
        episodes=grid_episodes.value,
        max_steps=grid_steps.value,
    )
    gui.demo(
        topic.grid_world_env,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    mo.hstack(
                        [
                            gui.figure(
                                viz.eco_rl.grid_world(
                                    r["visits"], r["walls"], title="where a random policy goes"
                                )
                            ),
                            gui.facts(
                                {
                                    "episodes that reached the goal": r[
                                        "episodes that reached the goal"
                                    ],
                                    "mean episode length": sum(r["lengths"]) / len(r["lengths"]),
                                    "mean return": sum(r["returns"]) / len(r["returns"]),
                                }
                            ),
                        ],
                        justify="start",
                    ),
                    gui.facts(r["specs"]),
                ]
            ),
        ),
        note="The class itself is in `_make_grid_world_class` in the topic module: specs in "
        "`__init__`, then `_reset`, `_step` and `_set_seed`. A random walk rarely gets past "
        "the wall (dark cells), which is why the goal G needs a learning agent (torchrl/08).",
    )


@app.cell
def _(gui, mo, shown, topic, viz):
    _r = gui.run(topic.tensordict_layout)
    gui.demo(
        topic.tensordict_layout,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    mo.mermaid(
                        viz.eco_rl.layout_mermaid(
                            r["root keys after step()"], r["keys under 'next' after step()"]
                        )
                    ),
                    gui.facts(r),
                ]
            ),
        ),
        note="One TensorDict after `step`: the inputs at the root, everything the env "
        "returned under `next` (orange). `reward` exists only under `next`, because it "
        "belongs to the transition, not to a state.",
    )


@app.cell
def _(mo):
    roll_batch = mo.ui.slider(1, 8, value=4, label="envs in the batch", show_value=True)
    roll_steps = mo.ui.slider(40, 200, step=20, value=120, label="rollout steps", show_value=True)
    mo.hstack([roll_batch, roll_steps], justify="start", gap=2)
    return roll_batch, roll_steps


@app.cell
def _(gui, mo, roll_batch, roll_steps, shown, topic, viz):
    _r = gui.run(topic.rollout_and_done, steps=roll_steps.value, batch=roll_batch.value)

    def _render(r):
        _first = r["done"][0].nonzero().flatten().tolist()
        return mo.vstack(
            [
                mo.hstack(
                    [
                        gui.figure(
                            viz.eco_rl.paths_2d(
                                r["paths"], r["done"], title="point mass, pushed to the origin"
                            )
                        ),
                        gui.figure(
                            viz.eco_rl.series_panels(
                                {
                                    "reward of env 0": {"reward": r["reward"][0]},
                                    "done of env 0": {"done": r["done"][0].float()},
                                },
                                markers=_first,
                                width=4.5,
                            )
                        ),
                    ],
                    justify="start",
                ),
                gui.facts({k: v for k, v in r.items() if k not in ("paths", "done", "reward")}),
            ]
        )

    gui.demo(
        topic.rollout_and_done,
        shown(_r, _render),
        note="Each dot is the start of an episode: after 40 steps the env truncates, the "
        "rollout resets it, and a new path starts from a random point.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.random_actions, gui.facts(gui.run(topic.random_actions)))


@app.cell
def _(mo):
    builtin_steps = mo.ui.slider(20, 200, step=10, value=100, label="steps", show_value=True)
    builtin_seed = mo.ui.slider(0, 20, value=0, label="seed", show_value=True)
    mo.hstack([builtin_steps, builtin_seed], justify="start", gap=2)
    return builtin_seed, builtin_steps


@app.cell
def _(builtin_seed, builtin_steps, gui, mo, shown, topic, viz):
    _r = gui.run(topic.builtin_envs, steps=builtin_steps.value, seed=builtin_seed.value)

    def _render(r):
        _p, _t, _f = r["pendulum"], r["tictactoe"], r["financial"]
        _titles = [f"move {i + 1}: player {p}" for i, p in enumerate(_t["turns"])]
        return mo.vstack(
            [
                mo.md("**PendulumEnv** under random torques (angle 0 is upright)"),
                gui.figure(
                    viz.eco_rl.series_panels(
                        {
                            "angle (rad)": {"theta": _p["theta"]},
                            "angular velocity": {"theta_dot": _p["theta_dot"]},
                            "torque": {"action": _p["torque"]},
                            "reward": {"reward": _p["reward"]},
                        },
                        columns=2,
                    )
                ),
                mo.md("**TicTacToeEnv**, two random players"),
                gui.figure(viz.eco_rl.tictactoe_boards(list(_t["boards"]), _titles)),
                gui.facts({k: v for k, v in _t.items() if k not in ("boards",)}),
                mo.md("**FinancialRegimeEnv**, random hold / buy / sell"),
                gui.figure(
                    viz.eco_rl.series_panels(
                        {
                            "price": {"price": _f["price"]},
                            "holding": {"holding": _f["holding"]},
                            "reward": {"reward": _f["reward"]},
                        },
                    )
                ),
                gui.facts(
                    {k: v for k, v in r.items() if k not in ("pendulum", "tictactoe", "financial")}
                ),
            ]
        )

    gui.demo(topic.builtin_envs, shown(_r, _render))


@app.cell
def _(gui, topic):
    gui.demo(topic.creators_and_utils, gui.facts(gui.run(topic.creators_and_utils)))


if __name__ == "__main__":
    app.run()
