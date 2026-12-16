import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="captum/05 · Metrics and robustness")


@app.cell
def _():
    import marimo as mo
    import torch

    from torch_tour import gui, viz
    from torch_tour.ecosystem.captum import t05_metrics_robustness as topic
    from torch_tour.env import Unavailable

    return Unavailable, gui, mo, topic, torch, viz


@app.cell
def _(gui, topic):
    gui.topic_header(topic.TOPIC)


@app.cell
def _(mo):
    met_index = mo.ui.slider(0, 63, value=0, label="validation image", show_value=True)
    met_noise = mo.ui.slider(
        0.01, 0.5, step=0.01, value=0.1, label="infidelity noise", show_value=True
    )
    met_radius = mo.ui.slider(
        0.01, 0.3, step=0.01, value=0.05, label="sensitivity radius", show_value=True
    )
    mo.hstack([met_index, met_noise, met_radius], justify="start", gap=2)
    return met_index, met_noise, met_radius


@app.cell
def _(Unavailable, gui, met_index, met_noise, met_radius, mo, topic, viz):
    _m = gui.run(
        topic.infidelity_sensitivity,
        index=met_index.value,
        noise=met_noise.value,
        radius=met_radius.value,
    )
    if isinstance(_m, Unavailable):
        _out = _m
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.eco_interpret.grouped_bars(
                        {
                            r["method"]: {
                                "infidelity": r["infidelity"],
                                "sensitivity_max": r["sensitivity_max"],
                            }
                            for r in _m["rows"]
                        },
                        ylabel="lower is better",
                    )
                ),
                gui.table(_m["rows"]),
            ]
        )
    gui.demo(
        topic.infidelity_sensitivity,
        _out,
        note=(
            "Neither number alone picks a winner: smoothing lowers sensitivity, and a method "
            "can be stable and still unfaithful."
        ),
    )


@app.cell
def _(gui, mo):
    atk_steps = mo.ui.slider(1, 40, value=10, label="PGD steps", show_value=True)
    atk_show = mo.ui.slider(
        0.05, 0.3, step=0.05, value=0.15, label="epsilon for examples", show_value=True
    )
    atk_button = gui.run_button("Attack")
    mo.hstack([atk_steps, atk_show, atk_button], justify="start", gap=2)
    return atk_button, atk_show, atk_steps


@app.cell
def _(
    Unavailable,
    atk_button,
    atk_show,
    atk_steps,
    gui,
    mo,
    topic,
    torch,
    viz,
):
    if atk_button.value:
        _a = gui.run(topic.attack_accuracy, pgd_steps=atk_steps.value, show_epsilon=atk_show.value)
        if isinstance(_a, Unavailable):
            _out = _a
        else:
            _ex = _a["examples"]
            _images = torch.cat([_ex["clean"], _ex["FGSM"], _ex["PGD"]])
            _titles = [f"{n}: {p}" for n in ("clean", "FGSM", "PGD") for p in _a["predictions"][n]]
            _out = mo.vstack(
                [
                    gui.figure(
                        viz.eco_interpret.multi_line(
                            _a["accuracy"],
                            x=_a["epsilons"],
                            xlabel="epsilon (max change per pixel)",
                            ylabel="validation accuracy",
                        )
                    ),
                    gui.figure(
                        viz.eco_interpret.image_strip(_images, titles=_titles, columns=6, panel=1.5)
                    ),
                    gui.facts({"largest pixel change (FGSM)": _a["largest pixel change (FGSM)"]}),
                ]
            )
    else:
        _out = mo.md("*Press **Attack** to run this demo.*")
    gui.demo(
        topic.attack_accuracy,
        _out,
        note="Rows: clean, FGSM and PGD images, with the model's prediction above each.",
    )


@app.cell
def _(mo):
    mp_images = mo.ui.slider(1, 32, value=8, label="images", show_value=True)
    mp_mode = mo.ui.dropdown(["linear", "binary"], value="linear", label="search mode")
    mo.hstack([mp_images, mp_mode], justify="start", gap=2)
    return mp_images, mp_mode


@app.cell
def _(Unavailable, gui, mo, mp_images, mp_mode, topic, torch, viz):
    _p = gui.run(topic.min_noise, n_images=mp_images.value, mode=mp_mode.value)
    if isinstance(_p, Unavailable):
        _out = _p
    else:
        _parts = [gui.table(_p["rows"])]
        if _p["examples"]:
            _imgs = torch.stack([img for pair in _p["examples"] for img in pair[:2]])
            _titles = [t for _, _, lvl in _p["examples"] for t in ("clean", f"std {lvl:.2f}")]
            _parts.insert(
                0,
                gui.figure(viz.eco_interpret.image_strip(_imgs, titles=_titles, columns=8)),
            )
        _out = mo.vstack(_parts)
    gui.demo(
        topic.min_noise,
        _out,
        note=(
            "Empty cells: no noise level up to 1.5 flipped that image. Squares are the most "
            "robust class, and noise tends to push bars toward 'square'."
        ),
    )


@app.cell
def _(mo):
    cmp_eps = mo.ui.slider(0.02, 0.3, step=0.02, value=0.1, label="epsilon", show_value=True)
    cmp_noise = mo.ui.slider(0.05, 1.0, step=0.05, value=0.3, label="noise std", show_value=True)
    mo.hstack([cmp_eps, cmp_noise], justify="start", gap=2)
    return cmp_eps, cmp_noise


@app.cell
def _(Unavailable, cmp_eps, cmp_noise, gui, mo, topic, viz):
    _c = gui.run(topic.compare_attacks, epsilon=cmp_eps.value, noise_std=cmp_noise.value)
    if isinstance(_c, Unavailable):
        _out = _c
    else:
        _out = mo.vstack(
            [
                gui.figure(
                    viz.bar_chart(
                        {r["attack"]: r["mean"] for r in _c["rows"]},
                        ylabel="accuracy",
                        horizontal=True,
                    )
                ),
                gui.facts({k: v for k, v in _c.items() if k != "rows"}),
            ]
        )
    gui.demo(
        topic.compare_attacks,
        _out,
        note=(
            "A left-right mirror keeps every label of this task, a quarter turn swaps the bars: "
            "not every 'attack' is adversarial."
        ),
    )


if __name__ == "__main__":
    app.run()
