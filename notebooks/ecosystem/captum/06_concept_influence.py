import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="captum/06 · Concepts and influential examples",
)


@app.cell
def _():
    import marimo as mo
    import torch

    from torch_tour import gui, viz
    from torch_tour.ecosystem.captum import t06_concept_influence as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, torch, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(gui, mo):
    tcav_random = mo.ui.slider(1, 6, value=3, label="random concept sets", show_value=True)
    tcav_concept = mo.ui.slider(
        10, 100, step=10, value=40, label="images per concept", show_value=True
    )
    tcav_button = gui.run_button("Run TCAV")
    mo.hstack([tcav_random, tcav_concept, tcav_button], justify="start", gap=2)
    return tcav_button, tcav_concept, tcav_random


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    tcav_button,
    tcav_concept,
    tcav_random,
    topic,
    torch,
    viz,
):
    if tcav_button.value:
        _t = gui.run(topic.tcav_scores, n_random=tcav_random.value, n_concept=tcav_concept.value)
        if isinstance(_t, Unavailable):
            _out = _t
        else:
            _keys = list(dict.fromkeys((r["concept"], r["layer"]) for r in _t["rows"]))
            _classes = list(dict.fromkeys(r["class"] for r in _t["rows"]))
            _score = {
                (r["concept"], r["layer"], r["class"]): r["TCAV score (mean)"] for r in _t["rows"]
            }
            _matrix = torch.tensor(
                [[_score[(c, layer, k)] for k in _classes] for c, layer in _keys]
            )
            _examples = _t["concept examples"]
            _out = mo.vstack(
                [
                    gui.figure(
                        viz.eco_interpret.image_strip(
                            torch.cat(list(_examples.values())),
                            titles=[n for n in _examples for _ in range(4)],
                            columns=12,
                            panel=0.9,
                        )
                    ),
                    gui.figure(
                        viz.eco_interpret.matrix(
                            _matrix,
                            [f"{c} @ {layer}" for c, layer in _keys],
                            _classes,
                            title="TCAV score (mean over random sets)",
                            signed=False,
                        )
                    ),
                    gui.table(_t["rows"]),
                    gui.table(_t["cav accuracy"]),
                ]
            )
    else:
        _out = mo.md("*Press **Run TCAV** to run this demo (a few seconds).*")
    gui.demo(
        topic.tcav_scores,
        _out,
        note=(
            "At conv2 the concept 'horizontal' scores 1 for horizontal bars and 0 for vertical "
            "ones. At conv1 the scores do not follow the concept's meaning, although the CAV "
            "classifiers separate the concepts well there: a concept being detectable in a "
            "layer does not mean the class score increases along its direction."
        ),
    )


@app.cell
def _(mo):
    si_flipped = mo.ui.slider(1, 20, value=6, label="flipped labels", show_value=True)
    si_flipped
    return (si_flipped,)


@app.cell
def _(Unavailable, gui, mo, si_flipped, topic, viz):
    _s = gui.run(topic.self_influence, n_flipped=si_flipped.value)
    if isinstance(_s, Unavailable):
        _out = _s
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.ranked_bars(
                        _s["self-influence"]["TracInCP (all layers)"].tolist(),
                        highlight=_s["mislabeled"],
                        ylabel="self-influence (TracInCP)",
                        label="flipped label",
                    )
                ),
                gui.figure(
                    viz.eco_interpret.image_strip(
                        _s["top images"], titles=_s["top titles"], columns=8, panel=1.4
                    )
                ),
                gui.table(_s["rows"]),
            ]
        )
    gui.demo(
        topic.self_influence,
        _out,
        note="Red bars are the training images whose label was flipped on purpose.",
    )


@app.cell
def _(gui, mo):
    po_index = mo.ui.slider(0, 15, value=0, label="test image", show_value=True)
    po_k = mo.ui.slider(1, 8, value=4, label="k", show_value=True)
    po_dim = mo.ui.dropdown(
        {"no projection": 0, "4": 4, "16": 16, "64": 64}, value="16", label="projection_dim"
    )
    po_button = gui.run_button("Find influential examples")
    mo.hstack([po_index, po_k, po_dim, po_button], justify="start", gap=2)
    return po_button, po_dim, po_index, po_k


@app.cell
def _(
    Unavailable,
    gui,
    mo,
    po_button,
    po_dim,
    po_index,
    po_k,
    topic,
    torch,
    viz,
):
    if po_button.value:
        _p = gui.run(
            topic.proponents_opponents,
            test_index=po_index.value,
            k=po_k.value,
            projection_dim=po_dim.value,
        )
        if isinstance(_p, Unavailable):
            _out = _p
        else:
            _parts = [
                mo.md(f"Test image: **{_p['test label']}**, predicted **{_p['predicted']}**."),
                gui.figure(viz.eco_interpret.image_strip(_p["test image"][None], panel=1.6)),
            ]
            for _name, _entry in _p["found"].items():
                for _kind in ("proponents", "opponents"):
                    if _kind not in _entry:
                        continue
                    _idx = _entry[_kind]
                    _parts.append(mo.md(f"**{_name}**, {_kind}"))
                    _parts.append(
                        gui.figure(
                            viz.eco_interpret.image_strip(
                                _p["train images"][torch.tensor(_idx)],
                                titles=[_p["descriptions"][i] for i in _idx],
                                columns=8,
                                panel=1.5,
                            )
                        )
                    )
            _parts.append(
                gui.facts(
                    {
                        "RandProj proponents shared with TracInCPFast": _p[
                            "RandProj proponents shared with TracInCPFast"
                        ]
                    }
                )
            )
            _out = mo.vstack(_parts)
    else:
        _out = mo.md("*Press the button to train with checkpoints and run the four methods.*")
    gui.demo(
        topic.proponents_opponents,
        _out,
        note=(
            "Each training image is titled with its (possibly flipped) training label. "
            "Opponents of a correct prediction are often mislabeled look-alikes."
        ),
    )


if __name__ == "__main__":
    app.run()
