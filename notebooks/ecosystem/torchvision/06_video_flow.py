import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchvision/06 · Video and optical-flow models",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchvision import t06_video_flow as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo, topic):
    vc_names = mo.ui.multiselect(
        list(topic.video_models()),
        value=["r3d_18", "mc3_18", "r2plus1d_18", "swin3d_t"],
        label="models",
    )
    vc_frames = mo.ui.slider(2, 16, step=2, value=8, label="frames", show_value=True)
    vc_size = mo.ui.slider(32, 224, step=16, value=112, label="frame size", show_value=True)
    vc_button = gui.run_button("Build and classify")
    mo.hstack([vc_names, vc_frames, vc_size, vc_button], justify="start", gap=2)
    return vc_button, vc_frames, vc_names, vc_size


@app.cell
def _(Unavailable, gui, mo, topic, vc_button, vc_frames, vc_names, vc_size):
    def _classify():
        _rows = gui.run(
            topic.video_classifiers,
            names=tuple(vc_names.value),
            frames=vc_frames.value,
            size=vc_size.value,
        )
        return _rows if isinstance(_rows, Unavailable) else gui.table(_rows)

    gui.demo(
        topic.video_classifiers,
        _classify()
        if vc_button.value
        else mo.md(
            "*Press the button to build the models (MViT and S3D run at 16x224x224 and take several seconds).*"
        ),
        note="S3D and MViT override the requested size with their minimum; the input column "
        "shows what each model really received.",
    )


@app.cell
def _(mo, topic):
    vp_model = mo.ui.dropdown(list(topic.video_models()), value="r3d_18", label="weights of")
    vp_model
    return (vp_model,)


@app.cell
def _(Unavailable, gui, mo, topic, viz, vp_model):
    _p = gui.run(topic.video_preprocessing, model=vp_model.value)
    _out = (
        _p
        if isinstance(_p, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels(
                        [
                            (f"decoded frame {_i}", _f)
                            for _i, _f in enumerate(_p["first frames before"])
                        ]
                        + [
                            (f"preprocessed frame {_i} (channel 0)", _f)
                            for _i, _f in enumerate(_p["first frames after (channel 0, per frame)"])
                        ],
                        columns=4,
                        panel=1.8,
                    )
                ),
                gui.facts({_k: _v for _k, _v in _p.items() if not _k.startswith("first frames")}),
            ]
        )
    )
    gui.demo(
        topic.video_preprocessing,
        _out,
        note="The R(2+1)D family crops 112x112 out of 128x171; the transformer and S3D presets "
        "use 224 and different normalisation statistics.",
    )


@app.cell
def _(gui, mo):
    rf_dx = mo.ui.slider(-12, 12, value=6, label="dx", show_value=True)
    rf_dy = mo.ui.slider(-12, 12, value=-3, label="dy", show_value=True)
    rf_updates = mo.ui.slider(1, 24, value=6, label="num_flow_updates", show_value=True)
    rf_button = gui.run_button("Run RAFT")
    mo.hstack([rf_dx, rf_dy, rf_updates, rf_button], justify="start", gap=2)
    return rf_button, rf_dx, rf_dy, rf_updates


@app.cell
def _(Unavailable, gui, mo, rf_button, rf_dx, rf_dy, rf_updates, topic, viz):
    def _raft():
        _r = gui.run(
            topic.raft_flow, dx=rf_dx.value, dy=rf_dy.value, num_flow_updates=rf_updates.value
        )
        if isinstance(_r, Unavailable):
            return _r
        return mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels(
                        {
                            _k: _r[_k]
                            for _k in (
                                "frame 1",
                                "frame 2",
                                "true flow",
                                "predicted flow (random weights)",
                            )
                        },
                        columns=4,
                        panel=2.2,
                    )
                ),
                gui.figure(
                    viz.line_chart(
                        {"end-point error": _r["end-point error per update"]},
                        xlabel="update",
                        ylabel="pixels",
                    )
                ),
                gui.facts({_k: _r[_k] for _k in ("number of returned flows", "flow shape")}),
            ]
        )

    gui.demo(
        topic.raft_flow,
        _raft() if rf_button.value else mo.md("*Press the button to run RAFT.*"),
        note="The true flow is one colour: one direction and speed everywhere. Random weights "
        "give no improvement over the updates; the pretrained demo below does.",
    )


@app.cell
def _(gui, mo, topic):
    pf_model = mo.ui.dropdown(list(topic.flow_models()), value="raft_small", label="model")
    pf_download = mo.ui.switch(value=False, label="download weights")
    pf_button = gui.run_button("Run pretrained RAFT")
    mo.hstack([pf_model, pf_download, pf_button], justify="start", gap=2)
    return pf_button, pf_download, pf_model


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    pf_button,
    pf_download,
    pf_model,
    rf_dx,
    rf_dy,
    topic,
    viz,
):
    def _pretrained():
        _p = gui.run(
            topic.pretrained_flow,
            dx=rf_dx.value,
            dy=rf_dy.value,
            model=pf_model.value,
            download=pf_download.value,
        )
        if isinstance(_p, Unavailable):
            return _p
        return mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels({"predicted flow": _p["predicted flow"]}, panel=2.6)
                ),
                gui.figure(
                    viz.line_chart(
                        {"end-point error": _p["end-point error per update"]},
                        xlabel="update",
                        ylabel="pixels",
                    )
                ),
                gui.facts({_k: _p[_k] for _k in ("weights", "mean predicted (dx, dy)")}),
            ]
        )

    gui.demo(
        topic.pretrained_flow,
        _pretrained()
        if pf_button.value
        else mo.md("*Press the button to run this demo (uses dx, dy from above).*"),
    )


if __name__ == "__main__":
    app.run()
