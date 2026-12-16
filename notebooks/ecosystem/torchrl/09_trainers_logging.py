import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchrl/09 · Trainers, loggers, recorders and checkpoints",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchrl import t09_trainers_logging as topic
    from torch_tour.env import Unavailable

    def shown(result, render):
        """Render a result, or pass an Unavailable on for gui.demo to explain."""
        return result if isinstance(result, Unavailable) else render(result)

    return gui, mo, shown, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo):
    trainer_frames = mo.ui.dropdown([1500, 3000, 6000, 12000], value=6000, label="total frames")
    trainer_steps = mo.ui.slider(
        5, 100, step=5, value=25, label="optim steps per batch", show_value=True
    )
    trainer_button = gui.run_button("Run the Trainer")
    mo.hstack([trainer_frames, trainer_steps, trainer_button], justify="start", gap=2)
    return trainer_button, trainer_frames, trainer_steps


@app.cell
def _(
    gui,
    mo,
    shown,
    topic,
    trainer_button,
    trainer_frames,
    trainer_steps,
    viz,
):
    def _render(r):
        _logged = r["logged scalars"]
        _panels = {
            name: {name: [v for _, v in rows]}
            for name, rows in _logged.items()
            if name in ("loss", "grad_norm", "r_evaluation", "optim_steps")
        }
        return mo.vstack(
            [
                gui.figure(
                    viz.eco_rl.series_panels(
                        _panels, columns=2, xlabel="log call (every 500 frames)"
                    )
                ),
                gui.figure(
                    viz.line_chart(
                        {"epsilon": r["epsilon after each batch"]},
                        xlabel="batch",
                        title="custom post_steps op: epsilon annealing",
                    )
                ),
                gui.facts(
                    {
                        k: v
                        for k, v in r.items()
                        if k not in ("logged scalars", "epsilon after each batch")
                    }
                ),
            ]
        )

    gui.demo(
        topic.trainer_with_hooks,
        shown(
            gui.run(
                topic.trainer_with_hooks,
                total_frames=trainer_frames.value,
                optim_steps_per_batch=trainer_steps.value,
            ),
            _render,
        )
        if trainer_button.value
        else mo.md("*Press the button to run this demo.*"),
        note="The curves are read back from the CSV files the CSVLogger wrote, one file per "
        "scalar. `r_evaluation` comes from LogValidationReward's deterministic rollouts.",
    )


@app.cell
def _(mo):
    log_steps = mo.ui.slider(5, 200, step=5, value=20, label="steps", show_value=True)
    log_steps
    return (log_steps,)


@app.cell
def _(gui, log_steps, mo, shown, topic, viz):
    _r = gui.run(topic.logging_backends, steps=log_steps.value)
    gui.demo(
        topic.logging_backends,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    gui.figure(
                        viz.line_chart({"random_walk": r["values"]}, title="the logged scalar")
                    ),
                    gui.facts({k: v for k, v in r.items() if k != "values"}),
                ]
            ),
        ),
        note="Every run of this cell adds a TensorBoard run under `runs/torchrl-09`.",
    )


@app.cell
def _(gui, mo, shown, topic):
    _r = gui.run(topic.config_dataclasses)
    gui.demo(
        topic.config_dataclasses,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    mo.hstack(
                        [
                            mo.md(f"```yaml\n{r['ReplayBufferConfig as YAML']}```"),
                            mo.md(f"```yaml\n{r['ComposeConfig as YAML']}```"),
                        ],
                        justify="start",
                    ),
                    gui.facts({k: v for k, v in r.items() if "YAML" not in k}),
                ]
            ),
        ),
        note="These dataclasses are what the `sota-implementations` trainer recipes read from "
        "YAML; `hydra.utils.instantiate` turns each into the object its `_target_` names.",
    )


@app.cell
def _(mo):
    rec_steps = mo.ui.slider(4, 40, step=2, value=12, label="rollout steps", show_value=True)
    rec_steps
    return (rec_steps,)


@app.cell
def _(gui, mo, rec_steps, shown, topic, viz):
    _r = gui.run(topic.recorders, steps=rec_steps.value)
    gui.demo(
        topic.recorders,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    gui.figure(
                        viz.image_grid(
                            r["video frames"].float(),
                            columns=8,
                            titles=[f"frame {i}" for i in range(len(r["video frames"]))],
                        )
                    ),
                    gui.facts({k: v for k, v in r.items() if k != "video frames"}),
                ]
            ),
        ),
        note="With skip left unset, VideoRecorder keeps every second frame of an unbatched "
        "env (every frame of a batched one); the reset frame counts too, so a 12-step "
        "rollout (13 frames) gives 6. TensorDictRecorder is called with a tag set by hand: "
        "see the comment in the code for the TorchRL 0.15 bug this works around.",
    )


@app.cell
def _(gui, topic):
    gui.demo(
        topic.checkpoints,
        gui.facts(gui.run(topic.checkpoints)),
        note="The rotation keeps the newest two checkpoints (3 and 4) and the best by score "
        "(2, score 9). `rng` was saved but not requested, so it is reported as unrequested.",
    )


if __name__ == "__main__":
    app.run()
