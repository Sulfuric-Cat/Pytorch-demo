import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="full",
    app_title="torchvision/02 · Augmentation policies, CutMix and MixUp, custom transforms",
)


@app.cell
def _():
    import marimo as mo

    from torch_tour import gui, viz
    from torch_tour.ecosystem.torchvision import t02_augment as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    comp_p = mo.ui.slider(0.0, 1.0, step=0.05, value=0.3, label="RandomApply p", show_value=True)
    comp_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([comp_p, comp_seed], justify="start", gap=2)
    return comp_p, comp_seed


@app.cell
def _(Unavailable, comp_p, comp_seed, gui, mo, topic, viz):
    _c = gui.run(topic.composition, p_apply=comp_p.value, seed=comp_seed.value)
    _out = (
        _c
        if isinstance(_c, Unavailable)
        else mo.vstack(
            [
                mo.hstack(
                    [
                        gui.figure(viz.bar_chart(_freq, ylabel="share of 400 calls", title=_name))
                        for _name, _freq in _c["frequencies"].items()
                    ],
                    wrap=True,
                ),
                gui.figure(viz.eco_vision.image_panels(_c["samples"], columns=8, panel=1.6)),
            ]
        )
    )
    gui.demo(
        topic.composition,
        _out,
        note="Top: what ran in each of 400 calls (letters in execution order). RandomOrder "
        "gives each of the 6 orders about 1/6. Bottom: eight draws of a pipeline built from the "
        "same containers.",
    )


@app.cell
def _(mo):
    aa_magnitude = mo.ui.slider(0, 30, value=9, label="RandAugment magnitude", show_value=True)
    aa_severity = mo.ui.slider(1, 10, value=3, label="AugMix severity", show_value=True)
    aa_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([aa_magnitude, aa_severity, aa_seed], justify="start", gap=2)
    return aa_magnitude, aa_seed, aa_severity


@app.cell
def _(Unavailable, aa_magnitude, aa_seed, aa_severity, gui, topic, viz):
    _a = gui.run(
        topic.auto_augment_gallery,
        magnitude=aa_magnitude.value,
        severity=aa_severity.value,
        seed=aa_seed.value,
    )
    _out = (
        _a
        if isinstance(_a, Unavailable)
        else gui.figure(
            viz.eco_vision.image_panels(
                [
                    (f"{_name} #{_i}" if _i == 0 else f"#{_i}", _img)
                    for _name, _row in _a["rows"].items()
                    for _i, _img in enumerate(_row)
                ],
                columns=5,
                panel=1.9,
                title_size=7,
            )
        )
    )
    gui.demo(
        topic.auto_augment_gallery,
        _out,
        note="One row per policy, five draws each. Even at magnitude 0 some RandAugment draws "
        "change the picture: AutoContrast and Equalize have no magnitude. AugMix results stay "
        "close to the original by design, because the chains are blended with it.",
    )


@app.cell
def _(mo):
    mix_method = mo.ui.dropdown(
        ["CutMix", "MixUp", "RandomChoice([CutMix, MixUp])"], value="CutMix", label="method"
    )
    mix_alpha = mo.ui.slider(0.1, 4.0, step=0.1, value=1.0, label="alpha", show_value=True)
    mix_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([mix_method, mix_alpha, mix_seed], justify="start", gap=2)
    return mix_alpha, mix_method, mix_seed


@app.cell
def _(Unavailable, gui, mix_alpha, mix_method, mix_seed, mo, topic, viz):
    _m = gui.run(
        topic.cutmix_mixup, method=mix_method.value, alpha=mix_alpha.value, seed=mix_seed.value
    )
    _out = (
        _m
        if isinstance(_m, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels(
                        {f"before {_i} (label {_i})": _x for _i, _x in enumerate(_m["before"])}
                        | {f"after {_i}": _x for _i, _x in enumerate(_m["after"])},
                        columns=4,
                        panel=1.8,
                    )
                ),
                gui.figure(viz.eco_vision.label_matrix(_m["labels after"], title="mixed labels")),
                gui.facts(
                    {
                        "label rows sum to one": _m["label rows sum to one"],
                        "share of own pixels kept": _m["share of own pixels kept"],
                    }
                ),
            ]
        )
    )
    gui.demo(
        topic.cutmix_mixup,
        _out,
        note="Sample i is mixed with sample i-1 (the batch rolled by one). For CutMix the "
        "label weight equals the share of pixels kept; MixUp blends every pixel, so none is "
        "kept unchanged.",
    )


@app.cell
def _(mo):
    ct_fraction = mo.ui.slider(0.0, 0.5, step=0.05, value=0.25, label="max shift", show_value=True)
    ct_seed = mo.ui.number(0, 999, value=0, label="seed")
    mo.hstack([ct_fraction, ct_seed], justify="start", gap=2)
    return ct_fraction, ct_seed


@app.cell
def _(Unavailable, ct_fraction, ct_seed, gui, mo, topic, viz):
    _t = gui.run(topic.custom_transforms, fraction=ct_fraction.value, seed=ct_seed.value)
    _out = (
        _t
        if isinstance(_t, Unavailable)
        else mo.vstack(
            [
                gui.figure(
                    viz.eco_vision.image_panels(
                        {_k: _t[_k] for _k in ("before", "after", "mask after")},
                        columns=3,
                        panel=2.4,
                    )
                ),
                gui.facts(
                    {_k: _v for _k, _v in _t.items() if _k not in ("before", "after", "mask after")}
                ),
            ]
        )
    )
    gui.demo(
        topic.custom_transforms,
        _out,
        note="Boxes and mask move with the image. The registered Heatmap flips; the "
        "unregistered type and ColorJitter leave values unchanged, silently.",
    )


if __name__ == "__main__":
    app.run()
