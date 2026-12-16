import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchrl/07 · PPO from start to finish",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, tb, viz
    from torch_tour.ecosystem.torchrl import t07_ppo as topic
    from torch_tour.env import Unavailable

    def shown(result, render):
        """Render a result, or pass an Unavailable on for gui.demo to explain."""
        return result if isinstance(result, Unavailable) else render(result)

    return gui, mo, tb, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    comp_task = mo.ui.dropdown(["point-mass", "pendulum"], value="point-mass", label="task")
    comp_task
    return (comp_task,)


@app.cell
def _(comp_task, gui, topic):
    gui.demo(
        topic.ppo_components,
        gui.facts(gui.run(topic.ppo_components, task=comp_task.value)),
        note="`make_env` and `make_actor_critic` (above the demo in the topic module) build the "
        "environment and the two networks.",
    )


@app.cell
def _(gui, mo):
    task = mo.ui.dropdown(["point-mass", "pendulum"], value="point-mass", label="task")
    frames = mo.ui.dropdown(
        [5_000, 10_000, 20_000, 50_000, 100_000, 200_000], value=20_000, label="total frames"
    )
    batch = mo.ui.dropdown([250, 500, 1000, 2000], value=1000, label="frames per batch")
    epochs = mo.ui.slider(1, 20, value=8, label="epochs", show_value=True)
    lr = mo.ui.dropdown([1e-4, 3e-4, 1e-3, 3e-3], value=3e-4, label="lr")
    clip = mo.ui.slider(0.05, 0.5, step=0.05, value=0.2, label="clip epsilon", show_value=True)
    entropy = mo.ui.dropdown([0.0, 1e-3, 1e-2, 1e-1], value=1e-3, label="entropy coeff")
    train_button = gui.run_button("Train PPO")
    mo.vstack(
        [
            mo.hstack([task, frames, batch, epochs], justify="start", gap=2),
            mo.hstack([lr, clip, entropy, train_button], justify="start", gap=2),
        ]
    )
    return batch, clip, entropy, epochs, frames, lr, task, train_button


@app.cell
def _(
    batch,
    clip,
    entropy,
    epochs,
    frames,
    gui,
    lr,
    mo,
    task,
    tb,
    topic,
    train_button,
    viz,
):
    def _render(records):
        _evals = [r for r in records if r.eval_return == r.eval_return]
        _panels = {
            "episode return (training, with exploration)": {
                "train": [r.episode_return for r in records]
            },
            "losses": {
                "objective": [r.loss_objective for r in records],
                "critic": [r.loss_critic for r in records],
            },
            "policy entropy": {"entropy": [r.entropy for r in records]},
            "update size": {
                "KL(old, new)": [r.kl_approx for r in records],
                "clip fraction": [r.clip_fraction for r in records],
            },
        }
        _parts = [
            gui.figure(viz.eco_rl.series_panels(_panels, columns=2, xlabel="iteration (one batch)"))
        ]
        _last_path = next((r.eval_path for r in reversed(records) if r.eval_path is not None), None)
        if _last_path is not None:
            _parts.append(
                gui.figure(
                    viz.eco_rl.paths_2d(
                        _last_path.unsqueeze(0),
                        title=f"deterministic evaluation after iteration {_evals[-1].iteration}",
                        limit=1.5,
                        labels=["policy"],
                    )
                )
            )
        _parts.append(gui.facts(topic.summarize(records)))
        return gui.demo(
            topic.train_ppo,
            mo.vstack(_parts),
            note="Logged to TensorBoard under `runs/torchrl-07`. The point mass learns in "
            "about 20k frames; the pendulum swing-up needs a few hundred thousand, which "
            "takes many minutes on a CPU. A clip fraction near 0 and a tiny KL mean the "
            "updates have become small (the learning rate decays to 0).",
        )

    if train_button.value:
        gui.live(
            topic.train_ppo(
                task=task.value,
                total_frames=frames.value,
                frames_per_batch=batch.value,
                epochs=epochs.value,
                lr=lr.value,
                clip_epsilon=clip.value,
                entropy_coeff=entropy.value,
                writer=tb.make_writer(topic.TOPIC.id),
            ),
            _render,
            every=1,
        )
    else:
        mo.output.replace(
            gui.demo(topic.train_ppo, mo.md("*Press **Train PPO** to run this demo.*"))
        )


if __name__ == "__main__":
    app.run()
