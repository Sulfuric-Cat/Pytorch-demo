import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="torchvision/09 · Datasets")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchvision import t09_datasets as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    fd_n = mo.ui.slider(8, 64, step=8, value=16, label="size", show_value=True)
    fd_classes = mo.ui.slider(2, 10, value=4, label="num_classes", show_value=True)
    fd_seed = mo.ui.number(0, 999, value=0, label="random_offset")
    mo.hstack([fd_n, fd_classes, fd_seed], justify="start", gap=2)
    return fd_classes, fd_n, fd_seed


@app.cell
def _(Unavailable, fd_classes, fd_n, fd_seed, gui, mo, topic, viz):
    _f = gui.run(topic.fake_data, n=fd_n.value, num_classes=fd_classes.value, seed=fd_seed.value)
    _out = (
        _f
        if isinstance(_f, Unavailable)
        else mo.vstack(
            [
                gui.figure(viz.eco_vision.image_panels({"first batch": _f["grid"]}, panel=7.0)),
                mo.md(f"```\n{_f['repr']}\n```"),
                gui.facts({_k: _v for _k, _v in _f.items() if _k not in ("grid", "repr")}),
            ]
        )
    )
    gui.demo(
        topic.fake_data,
        _out,
        note="The pixels are standard-normal noise: values outside [0, 1] are clipped when converted to an image.",
    )


@app.cell
def _(mo):
    if_per = mo.ui.slider(1, 6, value=3, label="images per class", show_value=True)
    if_per
    return (if_per,)


@app.cell
def _(Unavailable, gui, if_per, mo, topic, viz):
    _i = gui.run(topic.image_folder, per_class=if_per.value)
    _out = (
        _i
        if isinstance(_i, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels(
                        {"ImageFolder items (one row per class)": _i["grid"]}, panel=3.0
                    )
                ),
                gui.facts({_k: _v for _k, _v in _i.items() if _k != "grid"}),
            ]
        )
    )
    gui.demo(
        topic.image_folder,
        _out,
        note="Each class folder also holds `notes.txt`: ImageFolder skips it (not an image "
        "extension), DatasetFolder with extensions=('.txt',) loads only those.",
    )


@app.cell
def _(mo):
    cv_flip = mo.ui.switch(value=True, label="flip")
    cv_flip
    return (cv_flip,)


@app.cell
def _(Unavailable, cv_flip, gui, mo, topic):
    _c = gui.run(topic.custom_vision_dataset, flip=cv_flip.value)
    _out = (
        _c
        if isinstance(_c, Unavailable)
        else mo.vstack(
            [
                mo.md(f"```\n{_c['repr']}\n```"),
                gui.facts({_k: _v for _k, _v in _c.items() if _k != "repr"}),
            ]
        )
    )
    gui.demo(topic.custom_vision_dataset, _out)


@app.cell
def _(mo):
    wv_seed = mo.ui.number(0, 999, value=0, label="seed")
    wv_seed
    return (wv_seed,)


@app.cell
def _(Unavailable, gui, mo, topic, viz, wv_seed):
    _w = gui.run(topic.wrap_for_v2, seed=wv_seed.value)
    _out = (
        _w
        if isinstance(_w, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels(
                        {"wrapped VOC item after zoom-out and flip": _w["drawn"]}, panel=3.0
                    )
                ),
                gui.facts({_k: _v for _k, _v in _w.items() if _k != "drawn"}),
            ]
        )
    )
    gui.demo(
        topic.wrap_for_v2,
        _out,
        note="The miniature VOC tree (one JPEG, one XML annotation, one image-set file) is "
        "written to a temporary folder, read, and deleted.",
    )


@app.cell
def _(Unavailable, gui, mo, topic, viz):
    _rows = gui.run(topic.catalogue)
    _out = (
        _rows
        if isinstance(_rows, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {
                            _t: sum(_r["task"] == _t for _r in _rows)
                            for _t in dict.fromkeys(_r["task"] for _r in _rows)
                        },
                        ylabel="datasets",
                        horizontal=True,
                    )
                ),
                gui.table(_rows, page_size=15),
            ]
        )
    )
    gui.demo(
        topic.catalogue,
        _out,
        note="CelebA and OxfordIIITPet appear twice: they offer both class labels and segmentation or box targets.",
    )


@app.cell
def _(gui, mo):
    rd_name = mo.ui.dropdown(["MNIST", "CIFAR10"], value="MNIST", label="dataset")
    rd_download = mo.ui.switch(value=False, label="download")
    rd_button = gui.run_button("Load")
    mo.hstack([rd_name, rd_download, rd_button], justify="start", gap=2)
    return rd_button, rd_download, rd_name


@app.cell
def _(Unavailable, gui, mo, rd_button, rd_download, rd_name, topic, viz):
    def _real():
        _r = gui.run(topic.real_dataset, name=rd_name.value, download=rd_download.value)
        if isinstance(_r, Unavailable):
            return _r
        return mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels({"first training images": _r["grid"]}, panel=5.0)
                ),
                gui.facts({_k: _v for _k, _v in _r.items() if _k != "grid"}),
            ]
        )

    gui.demo(
        topic.real_dataset,
        _real() if rd_button.value else mo.md("*Press the button to run this demo.*"),
    )


if __name__ == "__main__":
    app.run()
