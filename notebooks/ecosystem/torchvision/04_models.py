import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchvision/04 · Classification models and the weights API",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchvision import t04_models as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    reg_module = mo.ui.dropdown(
        ["classification", "detection", "segmentation", "video", "optical_flow"],
        value="classification",
        label="module",
    )
    reg_include = mo.ui.text(value="", label="include (glob)", placeholder="resnet*")
    reg_exclude = mo.ui.text(value="", label="exclude (glob)", placeholder="*_bn")
    mo.hstack([reg_module, reg_include, reg_exclude], justify="start", gap=2)
    return reg_exclude, reg_include, reg_module


@app.cell
def _(Unavailable, gui, mo, reg_exclude, reg_include, reg_module, topic, viz):
    _r = gui.run(
        topic.registry,
        module=reg_module.value,
        include=reg_include.value,
        exclude=reg_exclude.value,
    )
    _out = (
        _r
        if isinstance(_r, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(_r["models per sub-package"], ylabel="registered builders")
                ),
                mo.md(
                    f"**{len(_r['names'])} matching names:** "
                    + ", ".join(f"`{_n}`" for _n in _r["names"])
                ),
                gui.facts(
                    {_k: _r[_k] for _k in ("all registered", "first builder", "its signature")}
                ),
            ]
        )
    )
    gui.demo(
        topic.registry,
        _out,
        note="Try include `*mobilenet*` or exclude `*_bn` with module classification.",
    )


@app.cell
def _(mo):
    wa_model = mo.ui.dropdown(
        [
            "resnet50",
            "vit_b_16",
            "efficientnet_v2_s",
            "regnet_y_16gf",
            "swin_v2_t",
            "mobilenet_v3_large",
        ],
        value="resnet50",
        label="model",
    )
    wa_model
    return (wa_model,)


@app.cell
def _(Unavailable, gui, mo, topic, wa_model):
    _w = gui.run(topic.weights_api, model=wa_model.value)
    _out = (
        _w
        if isinstance(_w, Unavailable)
        else mo.vstack(
            [
                gui.table(_w["checkpoints"]),
                mo.md(f"```\n{_w['preprocessing']}\n```"),
                gui.facts(
                    {_k: _v for _k, _v in _w.items() if _k not in ("checkpoints", "preprocessing")}
                ),
            ]
        )
    )
    gui.demo(
        topic.weights_api,
        _out,
        note="Models with several checkpoints (try vit_b_16 or regnet_y_16gf) trade accuracy "
        "for cost; their preprocessing differs too (crop and resize size, interpolation).",
    )


@app.cell
def _(Unavailable, gui, mo, topic, viz):
    _t = gui.run(topic.metadata_table)
    _out = (
        _t
        if isinstance(_t, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.scatter_labeled(
                        _t,
                        x="GFLOPS",
                        y="acc@1",
                        label="model",
                        logx=True,
                        title="ImageNet top-1 accuracy against compute (from the metadata)",
                        pareto=True,
                    )
                ),
                gui.table(_t, page_size=10),
            ]
        )
    )
    gui.demo(
        topic.metadata_table,
        _out,
        note="Orange: models that no other model beats on both accuracy and compute (the Pareto "
        "front); only those are labelled. The table lists all 80.",
    )


@app.cell
def _(gui, mo, topic):
    fs_families = mo.ui.multiselect(
        list(topic.family_table()),
        value=[
            "mobilenet_v3_small",
            "shufflenet_v2_x0_5",
            "resnet18",
            "efficientnet_b0",
            "vit_b_32",
        ],
        label="models",
    )
    fs_size = mo.ui.slider(32, 224, step=32, value=128, label="input size", show_value=True)
    fs_button = gui.run_button("Build and time")
    mo.hstack([fs_families, fs_size, fs_button], justify="start", gap=2)
    return fs_button, fs_families, fs_size


@app.cell
def _(Unavailable, fs_button, fs_families, fs_size, gui, mo, topic, viz):
    def _speed():
        _rows = gui.run(topic.family_speed, families=tuple(fs_families.value), size=fs_size.value)
        if isinstance(_rows, Unavailable):
            return _rows
        return mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.scatter_labeled(
                        _rows,
                        x="params (M)",
                        y="latency ms",
                        label="model",
                        logx=True,
                        title="parameters are not speed",
                    )
                ),
                gui.table(_rows),
            ]
        )

    gui.demo(
        topic.family_speed,
        _speed() if fs_button.value else mo.md("*Press the button to build the models.*"),
        note="Parameter count is a poor predictor of latency: compare the positions in the "
        "scatter. The first call is excluded as warm-up; timings on a shared machine are noisy.",
    )


@app.cell
def _(gui, mo):
    pi_model = mo.ui.dropdown(
        ["mobilenet_v3_small", "shufflenet_v2_x0_5", "squeezenet1_1", "resnet18"],
        value="mobilenet_v3_small",
        label="model",
    )
    pi_download = mo.ui.switch(value=False, label="download weights")
    pi_button = gui.run_button("Classify")
    mo.hstack([pi_model, pi_download, pi_button], justify="start", gap=2)
    return pi_button, pi_download, pi_model


@app.cell
def _(Unavailable, gui, mo, pi_button, pi_download, pi_model, topic):
    def _infer():
        _p = gui.run(topic.pretrained_inference, model=pi_model.value, download=pi_download.value)
        if isinstance(_p, Unavailable):
            return _p
        return mo.vstack([gui.facts({"weights": _p["weights"]}), gui.table(_p["top-5"])])

    gui.demo(
        topic.pretrained_inference,
        _infer() if pi_button.value else mo.md("*Press the button to run this demo.*"),
    )


if __name__ == "__main__":
    app.run()
