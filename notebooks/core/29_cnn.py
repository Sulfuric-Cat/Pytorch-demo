import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="core/29 · CNN training: filters and feature maps",
)


@app.cell
def _():
    import marimo as mo
    import torch

    from torch_tour import gui, tb, viz
    from torch_tour.core import t29_cnn as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, tb, topic, torch, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, torch, viz):
    def curves_of(records):
        """Loss and accuracy of a CNN run, one panel each."""
        _panels = {
            "loss": {"train": [r.loss for r in records], "val": [r.val_loss for r in records]},
            "accuracy": {
                "train": [r.accuracy for r in records],
                "val": [r.val_accuracy for r in records],
            },
        }
        return gui.figure(viz.training.curve_panels(_panels, columns=2, log=["loss"]))

    def filters_of(records):
        """First-layer filters at the first step and at the latest step that kept them."""
        _kept = [r for r in records if r.filters is not None]
        _first, _last = _kept[0], _kept[-1]
        _n = len(_first.filters)
        _titles = [f"{i}: step {_first.step}" for i in range(_n)]
        _titles += [f"{i}: step {_last.step}" for i in range(_n)]
        _grid = viz.training.signed_image_grid(
            torch.cat([_first.filters, _last.filters]), columns=min(_n, 8), titles=_titles
        )
        return gui.figure(_grid)

    return curves_of, filters_of


@app.cell
def _(gui, mo):
    train_dataset = mo.ui.dropdown(["shapes", "digits"], value="shapes", label="dataset")
    train_steps = mo.ui.slider(20, 400, step=20, value=100, label="steps", show_value=True)
    train_lr = mo.ui.dropdown([0.001, 0.003, 0.01, 0.03], value=0.01, label="lr")
    train_channels = mo.ui.slider(2, 16, step=2, value=8, label="conv1 channels", show_value=True)
    train_noise = mo.ui.slider(0.0, 0.6, step=0.1, value=0.3, label="pixel noise", show_value=True)
    train_button = gui.run_button("Train")
    mo.hstack(
        [train_dataset, train_steps, train_lr, train_channels, train_noise, train_button],
        justify="start",
    )
    return (
        train_button,
        train_channels,
        train_dataset,
        train_lr,
        train_noise,
        train_steps,
    )


@app.cell
def _(
    curves_of,
    filters_of,
    gui,
    mo,
    tb,
    topic,
    train_button,
    train_channels,
    train_dataset,
    train_lr,
    train_noise,
    train_steps,
):
    def _render(records):
        return gui.demo(
            topic.train_cnn,
            mo.vstack([curves_of(records), filters_of(records)]),
            note=(
                "Shapes are learned in a few dozen steps; the ten digits need a few hundred. "
                "The filter grid shares one color scale: blue is negative, red positive. "
                "Logged to TensorBoard under `runs/core-29` (filters in the Images tab)."
            ),
        )

    if train_button.value:
        _writer = tb.make_writer(topic.TOPIC.id)
        gui.live(
            topic.train_cnn(
                dataset=train_dataset.value,
                steps=train_steps.value,
                lr=train_lr.value,
                channels=train_channels.value,
                noise=train_noise.value,
                writer=_writer,
            ),
            _render,
            every=10,
        )
        _writer.close()
    else:
        mo.output.replace(gui.demo(topic.train_cnn, mo.md("*Press **Train** to run this demo.*")))


@app.cell
def _(mo):
    mo.md(r"""
    ## Looking inside a trained network

    The next demos share one trained network per dataset and number of steps (trained once,
    then cached). The digits need more steps than the shapes to be recognised well.
    """)


@app.cell
def _(mo):
    look_dataset = mo.ui.dropdown(["shapes", "digits"], value="shapes", label="dataset")
    look_steps = mo.ui.slider(0, 80, step=10, value=60, label="training steps", show_value=True)
    look_index = mo.ui.slider(0, 31, value=0, label="validation image", show_value=True)
    mo.hstack([look_dataset, look_steps, look_index], justify="start", gap=2)
    return look_dataset, look_index, look_steps


@app.cell
def _(gui, look_dataset, look_steps, mo, topic, torch, viz):
    _f = gui.run(topic.filters_before_after, dataset=look_dataset.value, steps=look_steps.value)
    _n = len(_f["before"])
    _ratios = _f["variation across rows / across columns"]
    gui.demo(
        topic.filters_before_after,
        mo.vstack(
            [
                gui.figure(
                    viz.training.signed_image_grid(
                        torch.cat([_f["before"], _f["after"]]),
                        columns=_n,
                        titles=[f"before {i}" for i in range(_n)]
                        + [f"after {i}: {r:.2g}" for i, r in enumerate(_ratios)],
                    )
                ),
                gui.facts({k: v for k, v in _f.items() if k not in ("before", "after", "change")}),
            ]
        ),
        note=(
            "The number after each trained filter is its row/column variation ratio: large for "
            "horizontal stripes, near zero for vertical ones. Set the steps to 0 to see two "
            "identical rows."
        ),
    )


@app.cell
def _(gui, look_dataset, look_index, look_steps, mo, topic, viz):
    _m = gui.run(
        topic.feature_maps,
        dataset=look_dataset.value,
        index=look_index.value,
        steps=look_steps.value,
    )
    # Only the image-like outputs; flatten and fc are vectors and go in the table.
    _maps = {"input": _m["image"], **{k: v for k, v in _m["maps"].items() if v.ndim == 3}}
    gui.demo(
        topic.feature_maps,
        mo.vstack(
            [
                gui.figure(viz.training.image_rows(_maps, signed=("conv1", "conv2"))),
                gui.facts({k: v for k, v in _m.items() if k not in ("image", "maps")}),
            ]
        ),
        note=(
            "One row per layer, one panel per channel. Convolution outputs are signed "
            "(blue-white-red); ReLU sets the negatives to zero; max pooling halves the size; "
            "the average pool leaves a 2x2 summary per channel for the linear layer."
        ),
    )


@app.cell
def _(gui, look_dataset, look_index, look_steps, mo, topic, viz):
    _s = gui.run(
        topic.saliency,
        dataset=look_dataset.value,
        index=look_index.value,
        steps=look_steps.value,
    )
    gui.demo(
        topic.saliency,
        mo.vstack(
            [
                gui.figure(
                    viz.training.image_panels(
                        {k: _s[k] for k in ("image", "saliency", "gradient x input")},
                        signed=("gradient x input",),
                        gray=("image",),
                    )
                ),
                gui.facts(
                    {
                        k: v
                        for k, v in _s.items()
                        if k not in ("image", "gradient", "saliency", "gradient x input")
                    }
                ),
            ]
        ),
        note=(
            "Bright saliency marks pixels where a small change would move the winning score "
            "most. Pick an image the network gets wrong and see what it looked at."
        ),
    )


@app.cell
def _(gui, mo):
    confusion_dataset = mo.ui.dropdown(["digits", "shapes"], value="digits", label="dataset")
    confusion_steps = mo.ui.slider(
        10, 300, step=10, value=80, label="training steps", show_value=True
    )
    confusion_noise = mo.ui.slider(
        0.0, 0.6, step=0.1, value=0.2, label="test pixel noise", show_value=True
    )
    # Training the ten-class network takes about a second.
    confusion_button = gui.run_button("Train and evaluate")
    mo.hstack(
        [confusion_dataset, confusion_steps, confusion_noise, confusion_button], justify="start"
    )
    return (
        confusion_button,
        confusion_dataset,
        confusion_noise,
        confusion_steps,
    )


@app.cell
def _(
    confusion_button,
    confusion_dataset,
    confusion_noise,
    confusion_steps,
    gui,
    mo,
    topic,
    viz,
):
    if confusion_button.value:
        _c = gui.run(
            topic.confusion,
            dataset=confusion_dataset.value,
            steps=confusion_steps.value,
            test_noise=confusion_noise.value,
        )
        _out = mo.vstack(
            [
                gui.figure(viz.training.confusion_matrix(_c["matrix"], _c["labels"]), dpi=110),
                gui.facts({k: v for k, v in _c.items() if k not in ("matrix", "labels")}),
            ]
        )
    else:
        _out = mo.md("*Press the button to run this demo.*")
    gui.demo(
        topic.confusion,
        _out,
        note=(
            "Digits that differ by one segment (8 and 0, 8 and 9, 8 and 6) are typical "
            "mistakes early in training. More steps empty the off-diagonal cells."
        ),
    )


@app.cell
def _(mo):
    cl_batch = mo.ui.slider(1, 64, value=16, label="batch", show_value=True)
    cl_size = mo.ui.slider(16, 128, step=16, value=64, label="image size", show_value=True)
    mo.hstack([cl_batch, cl_size], justify="start", gap=2)
    return cl_batch, cl_size


@app.cell
def _(cl_batch, cl_size, gui, topic):
    gui.demo(
        topic.channels_last,
        gui.facts(gui.run(topic.channels_last, batch=cl_batch.value, size=cl_size.value)),
        note=(
            "Same shape, same values, different strides. The timings are measured once on a "
            "shared machine: they are reported, not promised."
        ),
    )


@app.cell
def _(mo):
    aug_seed = mo.ui.number(0, 999, value=0, label="seed")
    aug_seed
    return (aug_seed,)


@app.cell
def _(aug_seed, gui, mo, topic, viz):
    _a = gui.run(topic.augmentation, seed=aug_seed.value)
    gui.demo(
        topic.augmentation,
        mo.vstack(
            [
                gui.figure(
                    viz.training.image_rows(
                        _a["examples"], column_titles=_a["labels"], value_range=(0.0, 1.0)
                    )
                ),
                gui.table(_a["rows"]),
            ]
        ),
        note=(
            "Accuracy of the network trained on unaltered shapes. rot90 changes the label "
            "(a horizontal bar becomes a vertical one), so it is not a valid augmentation "
            "for this task; roll moves shapes to places the network rarely saw."
        ),
    )


@app.cell
def _(gui, mo):
    mnist_download = mo.ui.switch(value=False, label="download MNIST (about 12 MB)")
    mnist_steps = mo.ui.slider(50, 1000, step=50, value=300, label="steps", show_value=True)
    mnist_button = gui.run_button("Train on MNIST")
    mo.hstack([mnist_download, mnist_steps, mnist_button], justify="start", gap=2)
    return mnist_button, mnist_download, mnist_steps


@app.cell
def _(
    Unavailable,
    curves_of,
    filters_of,
    gui,
    mnist_button,
    mnist_download,
    mnist_steps,
    mo,
    tb,
    topic,
):
    def _render(records):
        return gui.demo(
            topic.mnist,
            mo.vstack([curves_of(records), filters_of(records)]),
            note="The same SmallCNN class with 16 filters and 10 outputs, on 28x28 digits.",
        )

    if mnist_button.value:
        _writer = tb.make_writer(topic.TOPIC.id, run="mnist")
        try:
            # The demo is a generator: a missing library or a switched-off
            # download only raises once the first record is requested.
            _steps = gui.run(
                topic.mnist, download=mnist_download.value, steps=mnist_steps.value, writer=_writer
            )
            if isinstance(_steps, Unavailable):
                raise _steps
            gui.live(_steps, _render, every=25)
        except Unavailable as _err:
            mo.output.replace(gui.demo(topic.mnist, _err))
        finally:
            _writer.close()
    else:
        mo.output.replace(
            gui.demo(
                topic.mnist,
                mo.md(
                    "*Switch the download on, then press **Train on MNIST**. "
                    "Nothing is downloaded otherwise.*"
                ),
            )
        )


if __name__ == "__main__":
    app.run()
