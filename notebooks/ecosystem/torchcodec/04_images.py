import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchcodec/04 · Image decoding and encoding",
)


@app.cell
def _():
    import marimo as mo
    import torch

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchcodec import t04_images as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, torch, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(Unavailable, gui, mo, topic, torch, viz):
    _f = gui.run(topic.formats)
    gui.demo(
        topic.formats,
        _f
        if isinstance(_f, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.image_grid(
                        torch.stack(list(_f["images"].values())),
                        columns=7,
                        titles=list(_f["images"]),
                    )
                ),
                gui.table(_f["rows"]),
                gui.facts({"decode_image on a BMP file": _f["BMP and other formats"]}),
            ]
        ),
        note="WebP, GIF and AVIF files are written with Pillow; torchcodec decodes them. GIF has a 256-color palette, hence its small error.",
    )


@app.cell
def _(Unavailable, gui, mo, topic, viz):
    _m = gui.run(topic.read_modes)
    gui.demo(
        topic.read_modes,
        _m
        if isinstance(_m, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.heatmap_grid(
                        {"mode=GRAY": _m["gray"][0], "alpha channel": _m["alpha"][0]}, columns=2
                    )
                ),
                mo.hstack(
                    [
                        gui.facts(_m["modes"]),
                        gui.facts(_m["dtypes"]),
                        mo.vstack([gui.facts(_m["rotation"]), gui.facts(_m["animation"])]),
                    ],
                    align="start",
                ),
            ]
        ),
    )


@app.cell
def _(gui):
    qc_button = gui.run_button("Encode at every quality")
    qc_button
    return (qc_button,)


@app.cell
def _(Unavailable, gui, mo, qc_button, topic, torch, viz):
    _q = gui.run(topic.quality_curves) if qc_button.value else None
    if _q is None:
        _out = mo.md("*Press the button: ten JPEG and ten PNG encodes.*")
    elif isinstance(_q, Unavailable):
        _out = _q
    else:
        _j = _q["jpeg"]
        _out = mo.vstack(
            [
                mo.hstack(
                    [
                        gui.figure(
                            viz.eco_media.tradeoff(
                                {"JPEG": (_j["bytes"], _j["PSNR (dB)"])},
                                xlabel="file size (bytes)",
                                ylabel="PSNR (dB)",
                                labels={"JPEG": [f"q{q}" for q in _j["quality"]]},
                                logx=True,
                                title=f"raw RGB: {_q['raw bytes']} bytes",
                            )
                        ),
                        gui.figure(
                            viz.bar_chart(
                                {str(r["compression_level"]): r["bytes"] for r in _q["png"]},
                                ylabel="bytes",
                                title="PNG size by compression_level (always lossless)",
                                logy=True,
                            )
                        ),
                    ]
                ),
                gui.figure(
                    viz.image_grid(
                        torch.stack(list(_q["crops"].values())),
                        columns=4,
                        titles=list(_q["crops"]),
                    )
                ),
                gui.table(_q["png"]),
            ]
        )
    gui.demo(
        topic.quality_curves,
        _out,
        note="The crops zoom on the stripes and the disk edge, where JPEG's 8 x 8 blocks and half-resolution color show first.",
    )


@app.cell
def _(mo):
    bt_size = mo.ui.slider(1, 64, value=8, label="batch", show_value=True)
    bt_size
    return (bt_size,)


@app.cell
def _(bt_size, gui, topic):
    gui.demo(
        topic.batches_and_destinations,
        gui.facts(gui.run(topic.batches_and_destinations, batch=bt_size.value)),
    )


if __name__ == "__main__":
    app.run()
