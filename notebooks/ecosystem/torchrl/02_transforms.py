import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchrl/02 · Transforms and batched environments",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchrl import t02_transforms as topic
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
    gallery_category = mo.ui.dropdown(
        ["all", "observation", "reward", "episode", "action"], value="all", label="category"
    )
    gallery_steps = mo.ui.slider(2, 20, value=6, label="rollout steps", show_value=True)
    mo.hstack([gallery_category, gallery_steps], justify="start", gap=2)
    return gallery_category, gallery_steps


@app.cell
def _(gallery_category, gallery_steps, gui, shown, topic):
    _r = gui.run(topic.transform_gallery, steps=gallery_steps.value)
    gui.demo(
        topic.transform_gallery,
        shown(
            _r,
            lambda r: gui.table(
                [row for row in r if gallery_category.value in ("all", row["category"])],
                page_size=40,
            ),
        ),
        note="`+` an entry the transform adds, `-` one it removes, `~` a changed shape or "
        "dtype. The factories (one line per transform) are in `_gallery` in the topic module. "
        "Read the FrameSkipTransform note: some transforms assume a stateful simulator.",
    )


@app.cell
def _(mo):
    norm_frames = mo.ui.slider(50, 2000, step=50, value=400, label="frames", show_value=True)
    norm_frames
    return (norm_frames,)


@app.cell
def _(gui, mo, norm_frames, shown, topic, viz):
    _r = gui.run(topic.observation_normalization, frames=norm_frames.value)

    def _render(r):
        _groups = {
            dim: {
                "raw": float(r["raw std"][i]),
                "ObservationNorm": float(r["ObservationNorm std"][i]),
                "VecNormV2": float(r["VecNormV2 std"][i]),
            }
            for i, dim in enumerate(r["dims"])
        }
        _means = {
            dim: {
                "raw": float(r["raw mean"][i]),
                "ObservationNorm": float(r["ObservationNorm mean"][i]),
                "VecNormV2": float(r["VecNormV2 mean"][i]),
            }
            for i, dim in enumerate(r["dims"])
        }
        return mo.vstack(
            [
                mo.hstack(
                    [
                        gui.figure(
                            viz.eco_rl.bar_groups(_means, ylabel="mean", title="mean per dim")
                        ),
                        gui.figure(
                            viz.eco_rl.bar_groups(_groups, ylabel="std", title="std per dim")
                        ),
                    ],
                    justify="start",
                ),
                gui.facts(
                    {
                        k: v
                        for k, v in r.items()
                        if k.startswith("ObservationNorm l")
                        or k.startswith("ObservationNorm s")
                        or k.startswith("state")
                    }
                ),
            ]
        )

    gui.demo(
        topic.observation_normalization,
        shown(_r, _render),
        note="Velocities are about ten times smaller than positions before normalization. "
        "ObservationNorm's statistics come from a different random rollout than the one "
        "measured here, so its std is near 1, not exactly 1; raise the frames and it gets closer.",
    )


@app.cell
def _(mo):
    book_max = mo.ui.slider(5, 50, value=25, label="StepCounter max_steps", show_value=True)
    book_max
    return (book_max,)


@app.cell
def _(book_max, gui, mo, shown, topic, viz):
    _r = gui.run(topic.episode_bookkeeping, max_steps=book_max.value)
    gui.demo(
        topic.episode_bookkeeping,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    gui.figure(
                        viz.eco_rl.series_panels(
                            {
                                "StepCounter: steps": {"steps": r["steps"]},
                                "RewardSum: episode_reward": {
                                    "episode_reward": r["episode_reward"]
                                },
                                "InitTracker: is_init": {"is_init": r["is_init"]},
                                "TrajCounter: traj_count": {"traj_count": r["traj_count"]},
                                "done flags": {
                                    "truncated": r["truncated"],
                                    "terminated": r["terminated"],
                                },
                            },
                            markers=r["episode ends at"],
                        )
                    ),
                    gui.facts(
                        {k: v for k, v in r.items() if k in ("episode ends at", "transform chain")}
                    ),
                ]
            ),
        ),
        note="Dashed lines mark episode ends. The time limit only ever sets `truncated`.",
    )


@app.cell
def _(gui, mo, shown, topic, viz):
    _r = gui.run(topic.reward_transforms)
    gui.demo(
        topic.reward_transforms,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    gui.figure(
                        viz.eco_rl.series_panels(
                            {name: {name: values} for name, values in r["curves"].items()},
                            markers=r["episode ends at"],
                            columns=2,
                        )
                    ),
                ]
            ),
        ),
        note="BinarizeReward maps reward > 0 to 1 and the rest to 0, so this task with only "
        "negative rewards becomes all zeros: a reminder to check what a transform does to "
        "your reward range.",
    )


@app.cell
def _(mo):
    stack_frames = mo.ui.slider(2, 8, value=4, label="frames N", show_value=True)
    stack_frames
    return (stack_frames,)


@app.cell
def _(gui, mo, shown, stack_frames, topic, viz):
    _r = gui.run(topic.frame_stacking, frames=stack_frames.value)
    gui.demo(
        topic.frame_stacking,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    gui.figure(
                        viz.tensor_heatmap(
                            r["stacked"], title="rows: time; columns: x, y of each frame"
                        )
                    ),
                    gui.facts({k: v for k, v in r.items() if k != "stacked"}),
                ]
            ),
        ),
        note="Each row shifts left by two columns per step. At a reset the history is "
        "padded with the first frame ('same' padding), so the whole row repeats one value pair.",
    )


@app.cell
def _(mo):
    img_size = mo.ui.slider(16, 64, step=8, value=32, label="render size", show_value=True)
    img_crop = mo.ui.slider(8, 16, step=2, value=16, label="resize / crop", show_value=True)
    mo.hstack([img_size, img_crop], justify="start", gap=2)
    return img_crop, img_size


@app.cell
def _(gui, img_crop, img_size, mo, shown, topic, viz):
    _r = gui.run(topic.image_pipeline, size=img_size.value, crop=img_crop.value)

    def _render(r):
        _imgs = r["images"]
        _panels = [
            _imgs["pixels"],
            _imgs["resized"],
            _imgs["gray"].expand(3, -1, -1),
            _imgs["center_crop"],
            _imgs["top_left_crop"],
        ]
        _titles = ["ToTensorImage", "Resize", "GrayScale", "CenterCrop", "Crop"]
        _grid = mo.hstack(
            [
                gui.figure(viz.image_grid(_p.unsqueeze(0), columns=1, titles=[_t]))
                for _p, _t in zip(_panels, _titles, strict=True)
            ],
            justify="start",
        )
        return mo.vstack(
            [
                _grid,
                gui.figure(
                    viz.image_grid(_imgs["gray_stack"], columns=3, titles=["t-2", "t-1", "t"])
                ),
                gui.facts(r["shapes"]),
                mo.mermaid(viz.eco_rl.transform_pipeline_mermaid(r["pipeline"])),
            ]
        )

    gui.demo(
        topic.image_pipeline,
        shown(_r, _render),
        note="`RenderPoint` (in the topic module) is a transform written from scratch: "
        "`_apply_transform`, `_reset` and `transform_observation_spec` are all it needs. "
        "The ring marks the origin, the bright blob is the point mass.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.composing_transforms, gui.facts(gui.run(topic.composing_transforms)))


@app.cell
def _(mo):
    intervals = mo.ui.slider(2, 11, value=5, label="intervals", show_value=True)
    intervals
    return (intervals,)


@app.cell
def _(gui, intervals, topic):
    gui.demo(
        topic.action_transforms,
        gui.facts(gui.run(topic.action_transforms, intervals=intervals.value)),
    )


@app.cell
def _(gui, mo):
    batch_workers = mo.ui.slider(2, 4, value=2, label="envs", show_value=True)
    batch_steps = mo.ui.slider(10, 200, step=10, value=50, label="steps", show_value=True)
    # ParallelEnv starts one Python process per env: several seconds.
    batch_button = gui.run_button("Start the batched envs")
    mo.hstack([batch_workers, batch_steps, batch_button], justify="start", gap=2)
    return batch_button, batch_steps, batch_workers


@app.cell
def _(batch_button, batch_steps, batch_workers, gui, mo, shown, topic, viz):
    def _render(r):
        _rows = [{"env": name} | values for name, values in r["runs"].items()]
        _seconds = {name: values["seconds"] for name, values in r["runs"].items()}
        return mo.vstack(
            [
                gui.table(_rows),
                gui.figure(
                    viz.bar_chart(
                        _seconds, ylabel="seconds", title="rollout time (start-up excluded)"
                    )
                ),
            ]
        )

    gui.demo(
        topic.batched_envs,
        shown(
            gui.run(topic.batched_envs, workers=batch_workers.value, steps=batch_steps.value),
            _render,
        )
        if batch_button.value
        else mo.md("*Press the button to run this demo.*"),
        note="All three produce a (envs, steps) rollout. ParallelEnv's start-up (new "
        "processes importing torch) dwarfs the stepping of an env this cheap.",
    )


if __name__ == "__main__":
    app.run()
