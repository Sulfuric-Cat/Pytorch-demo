import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="torchvision/10 · Feature extraction")


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchvision import t10_feature_extraction as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    gn_model = mo.ui.dropdown(
        [
            "resnet18",
            "mobilenet_v3_small",
            "efficientnet_b0",
            "vit_b_32",
            "toy (training-only branch)",
        ],
        value="resnet18",
        label="model",
    )
    gn_model
    return (gn_model,)


@app.cell
def _(gn_model, gui, topic):
    gui.demo(
        topic.graph_node_names,
        gui.facts(gui.run(topic.graph_node_names, model=gn_model.value)),
        note="ViT shows nodes like `getitem` and `_assert`: tracing records every Python-level "
        "operation of forward, including shape checks.",
    )


@app.cell
def _(mo, topic):
    ef_nodes = mo.ui.multiselect(
        list(topic._resnet_nodes()),
        value=["relu", "layer1", "layer2", "layer3", "layer4"],
        label="return_nodes",
    )
    ef_nodes
    return (ef_nodes,)


@app.cell
def _(Unavailable, ef_nodes, gui, mo, topic, viz):
    _e = gui.run(topic.extract_features, nodes=tuple(ef_nodes.value)) if ef_nodes.value else None
    if _e is None:
        _out = mo.md("*Pick at least one node.*")
    elif isinstance(_e, Unavailable):
        _out = _e
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels(
                        {
                            f"{_k} {tuple(_v.shape)}": _v
                            for _k, _v in _e["channel-mean maps"].items()
                        },
                        columns=5,
                        panel=2.0,
                        cmap="magma",
                    )
                )
                if _e["channel-mean maps"]
                else mo.md("*No spatial feature map selected.*"),
                gui.facts({_k: _v for _k, _v in _e.items() if _k != "channel-mean maps"}),
            ]
        )
    gui.demo(
        topic.extract_features,
        _out,
        note="Each panel is the mean over channels of one feature map: resolution halves at "
        "every stage. With random weights the early maps still show the scene's shapes, because "
        "a convolution with any weights responds to local structure. Select `flatten` and "
        "`avgpool` is kept; `fc` never is.",
    )


@app.cell
def _(Unavailable, gui, mo, topic):
    _h = gui.run(topic.hooks_vs_extractor)
    _out = (
        _h
        if isinstance(_h, Unavailable)
        else mo.vstack(
            [
                gui.facts(
                    {_k: _v for _k, _v in _h.items() if _k != "generated forward (first lines)"}
                ),
                mo.md(f"```python\n{_h['generated forward (first lines)']}\n```"),
            ]
        )
    )
    gui.demo(
        topic.hooks_vs_extractor,
        _out,
        note="The generated code is the traced forward: every module call and every `+` is a line.",
    )


if __name__ == "__main__":
    app.run()
