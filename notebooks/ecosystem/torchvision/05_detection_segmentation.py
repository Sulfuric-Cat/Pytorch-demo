import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchvision/05 · Detection, segmentation and keypoint models",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchvision import t05_detection_segmentation as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo, topic):
    det_model = mo.ui.dropdown(
        list(topic.detectors()), value="fasterrcnn_mobilenet_v3_large_320_fpn", label="model"
    )
    det_size = mo.ui.slider(64, 320, step=32, value=160, label="min_size", show_value=True)
    det_seed = mo.ui.number(0, 999, value=0, label="seed")
    det_button = gui.run_button("Train step + inference")
    mo.hstack([det_model, det_size, det_seed, det_button], justify="start", gap=2)
    return det_button, det_model, det_seed, det_size


@app.cell
def _(
    Unavailable,
    det_button,
    det_model,
    det_seed,
    det_size,
    gui,
    mo,
    topic,
    viz,
):
    def _detect():
        _d = gui.run(
            topic.detection_io, model=det_model.value, size=det_size.value, seed=det_seed.value
        )
        if isinstance(_d, Unavailable):
            return _d
        return mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        _d["losses (train mode)"], ylabel="loss", title="train mode: losses"
                    )
                ),
                gui.figure(
                    viz.eco_vision.image_panels(
                        {"eval mode: top-5 predictions (random weights)": _d["drawn"]}, panel=3.2
                    )
                ),
                gui.facts(
                    {_k: _v for _k, _v in _d.items() if _k not in ("drawn", "losses (train mode)")}
                ),
            ]
        )

    gui.demo(
        topic.detection_io,
        _detect()
        if det_button.value
        else mo.md("*Press the button to run this demo (ResNet-50 models take several seconds).*"),
        note="The R-CNN models have two stages, so their losses come in pairs: the region "
        "proposal network (`objectness`, `rpn_box_reg`) and the box head (`classifier`, "
        "`box_reg`), plus `mask` or `keypoint`. The one-stage RetinaNet and SSD have a classification "
        "and a box-regression loss; FCOS adds a centerness loss (`bbox_ctrness`).",
    )


@app.cell
def _(gui, mo, topic):
    seg_model = mo.ui.dropdown(
        list(topic.segmenters()), value="lraspp_mobilenet_v3_large", label="model"
    )
    seg_aux = mo.ui.switch(value=False, label="aux_loss")
    seg_button = gui.run_button("Run")
    mo.hstack([seg_model, seg_aux, seg_button], justify="start", gap=2)
    return seg_aux, seg_button, seg_model


@app.cell
def _(Unavailable, gui, mo, seg_aux, seg_button, seg_model, topic, viz):
    def _segment():
        _s = gui.run(topic.segmentation_io, model=seg_model.value, aux_loss=seg_aux.value)
        if isinstance(_s, Unavailable):
            return _s
        return mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels(
                        {_k: _s[_k] for _k in ("label map", "predicted classes (random weights)")},
                        columns=2,
                        panel=2.6,
                        cmap="viridis",
                        same_scale=True,
                    )
                ),
                gui.facts(
                    {
                        _k: _v
                        for _k, _v in _s.items()
                        if _k not in ("label map", "predicted classes (random weights)")
                    }
                ),
            ]
        )

    gui.demo(
        topic.segmentation_io,
        _segment() if seg_button.value else mo.md("*Press the button to run this demo.*"),
        note="Turn aux_loss on for an FCN or DeepLabV3 model to get a second output, `aux`, "
        "from an intermediate layer.",
    )


@app.cell
def _(gui, mo, topic):
    zoo_names = mo.ui.multiselect(
        list(topic.detectors() + topic.segmenters()),
        value=[
            "fasterrcnn_mobilenet_v3_large_320_fpn",
            "ssdlite320_mobilenet_v3_large",
            "lraspp_mobilenet_v3_large",
            "deeplabv3_mobilenet_v3_large",
        ],
        label="models",
    )
    zoo_size = mo.ui.slider(64, 320, step=32, value=160, label="image size", show_value=True)
    zoo_button = gui.run_button("Build and run")
    mo.hstack([zoo_names, zoo_size, zoo_button], justify="start", gap=2)
    return zoo_button, zoo_names, zoo_size


@app.cell
def _(Unavailable, gui, mo, topic, viz, zoo_button, zoo_names, zoo_size):
    def _zoo():
        _rows = gui.run(topic.model_zoo, names=tuple(zoo_names.value), size=zoo_size.value)
        if isinstance(_rows, Unavailable):
            return _rows
        return mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {_r["model"]: _r["params (M)"] for _r in _rows},
                        ylabel="parameters (M)",
                        horizontal=True,
                    )
                ),
                gui.table(_rows),
            ]
        )

    gui.demo(
        topic.model_zoo,
        _zoo() if zoo_button.value else mo.md("*Press the button to build the selected models.*"),
    )


@app.cell
def _(gui, mo):
    pd_download = mo.ui.switch(value=False, label="download weights")
    pd_threshold = mo.ui.slider(
        0.0, 0.9, step=0.05, value=0.2, label="score threshold", show_value=True
    )
    pd_button = gui.run_button("Detect")
    mo.hstack([pd_download, pd_threshold, pd_button], justify="start", gap=2)
    return pd_button, pd_download, pd_threshold


@app.cell
def _(Unavailable, gui, mo, pd_button, pd_download, pd_threshold, topic, viz):
    def _pretrained():
        _p = gui.run(
            topic.pretrained_detection, download=pd_download.value, threshold=pd_threshold.value
        )
        if isinstance(_p, Unavailable):
            return _p
        return mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels({"SSDLite, COCO weights": _p["drawn"]}, panel=3.2)
                ),
                gui.table(_p["detections above threshold"])
                if _p["detections above threshold"]
                else mo.md("*No detection above the threshold.*"),
                gui.facts({"best score overall": _p["best score overall"]}),
            ]
        )

    gui.demo(
        topic.pretrained_detection,
        _pretrained() if pd_button.value else mo.md("*Press the button to run this demo.*"),
    )


if __name__ == "__main__":
    app.run()
