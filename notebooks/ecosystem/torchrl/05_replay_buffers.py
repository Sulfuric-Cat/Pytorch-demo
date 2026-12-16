import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="torchrl/05 · Replay buffers")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchrl import t05_replay_buffers as topic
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
    st_capacity = mo.ui.slider(2, 16, value=8, label="capacity", show_value=True)
    st_items = mo.ui.slider(1, 40, value=11, label="items written", show_value=True)
    mo.hstack([st_capacity, st_items], justify="start", gap=2)
    return st_capacity, st_items


@app.cell
def _(gui, mo, shown, st_capacity, st_items, topic, viz):
    _r = gui.run(topic.storages, capacity=st_capacity.value, items=st_items.value)
    gui.demo(
        topic.storages,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    gui.figure(
                        viz.eco_rl.storage_strip(
                            {"item in slot 0, 1, ...": r["LazyTensorStorage contents"]},
                            title="LazyTensorStorage after the writes (round-robin writer)",
                        )
                    ),
                    gui.facts(r),
                ]
            ),
        ),
        note="Write more items than slots: the oldest ones are overwritten, so slot k holds "
        "the newest item whose number is k modulo the capacity.",
    )


@app.cell
def _(mo):
    smp_size = mo.ui.slider(4, 32, value=12, label="buffer size", show_value=True)
    smp_batch = mo.ui.slider(1, 8, value=4, label="batch size", show_value=True)
    smp_batches = mo.ui.slider(1, 20, value=6, label="batches", show_value=True)
    mo.hstack([smp_size, smp_batch, smp_batches], justify="start", gap=2)
    return smp_batch, smp_batches, smp_size


@app.cell
def _(gui, mo, shown, smp_batch, smp_batches, smp_size, topic, viz):
    _r = gui.run(
        topic.samplers, size=smp_size.value, batch_size=smp_batch.value, batches=smp_batches.value
    )

    def _render(r):
        _rows = {}
        for _name in ("RandomSampler", "SamplerWithoutReplacement"):
            _rows[f"{_name}: drawn"] = r[_name]["batches"].flatten()
        _counts = {
            f"index {i}": {
                "RandomSampler": float(r["RandomSampler"]["times each index was drawn"][i]),
                "WithoutReplacement": float(
                    r["SamplerWithoutReplacement"]["times each index was drawn"][i]
                ),
            }
            for i in range(len(r["RandomSampler"]["times each index was drawn"]))
        }
        return mo.vstack(
            [
                gui.figure(
                    viz.eco_rl.storage_strip(
                        _rows, title="indices drawn, batch after batch", cmap="tab20"
                    )
                ),
                gui.figure(viz.eco_rl.bar_groups(_counts, ylabel="times drawn")),
            ]
        )

    gui.demo(
        topic.samplers,
        shown(_r, _render),
        note="Without replacement every index is drawn once per pass over the buffer.",
    )


@app.cell
def _(mo):
    sl_len = mo.ui.slider(2, 8, value=4, label="slice_len", show_value=True)
    sl_num = mo.ui.slider(1, 6, value=3, label="num_slices", show_value=True)
    mo.hstack([sl_len, sl_num], justify="start", gap=2)
    return sl_len, sl_num


@app.cell
def _(gui, mo, shown, sl_len, sl_num, topic, viz):
    _r = gui.run(topic.slice_sampling, slice_len=sl_len.value, num_slices=sl_num.value)
    gui.demo(
        topic.slice_sampling,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    gui.figure(
                        viz.eco_rl.storage_strip(
                            {
                                "stored: episode": r["stored episode ids"],
                                "sampled: episode": r["flat sample: episode"],
                                "sampled: step": r["flat sample: step in episode"],
                            },
                            title="four episodes of lengths 6, 9, 4 and 11, and a flat slice sample",
                        )
                    ),
                    gui.facts({k: v for k, v in r.items() if k not in ("stored episode ids",)}),
                ]
            ),
        ),
        note="Every slice has consecutive steps of a single episode. Raise slice_len above 4 "
        "and episode 2 (length 4) can no longer be sampled with strict lengths.",
    )


@app.cell
def _(mo):
    pr_alpha = mo.ui.slider(0.0, 1.0, step=0.1, value=0.7, label="alpha", show_value=True)
    pr_beta = mo.ui.slider(0.0, 1.0, step=0.1, value=0.5, label="beta", show_value=True)
    pr_samples = mo.ui.slider(200, 10000, step=200, value=2000, label="samples", show_value=True)
    mo.hstack([pr_alpha, pr_beta, pr_samples], justify="start", gap=2)
    return pr_alpha, pr_beta, pr_samples


@app.cell
def _(gui, mo, pr_alpha, pr_beta, pr_samples, shown, topic, viz):
    _r = gui.run(
        topic.prioritized, alpha=pr_alpha.value, beta=pr_beta.value, samples=pr_samples.value
    )
    gui.demo(
        topic.prioritized,
        shown(
            _r,
            lambda r: mo.vstack(
                [
                    gui.figure(
                        viz.eco_rl.priority_figure(
                            r["priorities"],
                            r["times sampled"],
                            r["expected"],
                            title=f"alpha = {pr_alpha.value}",
                        )
                    ),
                    gui.figure(
                        viz.bar_chart(
                            {
                                str(i): float(w)
                                for i, w in enumerate(r["importance weight per index"])
                            },
                            ylabel="importance weight",
                            title=f"(N P(i))^-beta / max, beta = {pr_beta.value}",
                        )
                    ),
                    gui.facts(
                        {
                            k: v
                            for k, v in r.items()
                            if k
                            not in (
                                "priorities",
                                "times sampled",
                                "expected",
                                "importance weight per index",
                            )
                        }
                    ),
                ]
            ),
        ),
        note="alpha = 0 samples uniformly whatever the priorities; beta = 0 makes every weight 1.",
    )


@app.cell
def _(gui, topic):
    gui.demo(topic.writers_and_transforms, gui.facts(gui.run(topic.writers_and_transforms)))


@app.cell
def _(gui, topic):
    gui.demo(topic.checkpointing, gui.facts(gui.run(topic.checkpointing)))


if __name__ == "__main__":
    app.run()
