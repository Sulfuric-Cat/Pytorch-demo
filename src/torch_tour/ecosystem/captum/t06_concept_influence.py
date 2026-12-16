"""captum/06 · Concepts and influential examples.

Two ways of explaining a model without pointing at input pixels. TCAV asks
whether a human-defined concept (here: horizontal stripes) matters for a
class, by learning the concept's direction in a hidden layer and checking
how often the class score increases along it. Influence methods ask which
training examples a prediction depends on: TracIn follows each training
example's gradient through saved checkpoints, and similarity influence
simply finds training examples with similar activations. Self-influence,
an example's influence on itself, is a practical tool: it finds mislabeled
training data.

Docs: https://captum.ai/api/concept.html
      https://captum.ai/api/influence.html
      https://arxiv.org/abs/1711.11279
      https://arxiv.org/abs/2002.08484
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from torch_tour import data
from torch_tour.ecosystem.captum.t01_gradient_attribution import (
    CLASSES,
    ShapesCNN,
    one_thread,
    quiet,
    train_shapes,
)
from torch_tour.env import optional_import
from torch_tour.registry import Api, Topic, demo

concept = optional_import("captum.concept")
influence = optional_import("captum.influence")
nearest_neighbors = optional_import("captum.influence._utils.nearest_neighbors")

TOPIC = Topic(
    id="captum/06",
    title="Concepts and influential examples",
    summary=(
        "TCAV with synthetic stripe concepts and a custom torch Classifier: which layers "
        "encode 'horizontal' and which classes use it. Then TracInCP, TracInCPFast, "
        "TracInCPFastRandProj and SimilarityInfluence on a small CNN trained with a few "
        "flipped labels and checkpoints in a temporary folder: proponents, opponents, and "
        "self-influence finding the mislabeled examples."
    ),
    requires=("lib:captum",),
    apis=(
        Api("captum.concept.ConceptInterpreter"),
        Api("captum.concept.TCAV"),
        Api("captum.concept.TCAV.interpret"),
        Api("captum.concept.TCAV.compute_cavs"),
        Api("captum.concept.Concept"),
        Api("captum.concept.Classifier"),
        Api("captum.concept.Classifier.train_and_eval"),
        Api("captum.concept.Classifier.weights"),
        Api("captum.concept.Classifier.classes"),
        Api("captum.influence.DataInfluence"),
        Api("captum.influence.TracInCPBase"),
        Api("captum.influence.TracInCP"),
        Api("captum.influence.TracInCP.influence"),
        Api("captum.influence.TracInCP.self_influence"),
        Api("captum.influence.TracInCPFast"),
        Api("captum.influence.TracInCPFast.self_influence"),
        Api("captum.influence.TracInCPFastRandProj"),
        Api("captum.influence.SimilarityInfluence"),
        Api("captum.influence.SimilarityInfluence.influence"),
        Api(
            "captum.influence._utils.nearest_neighbors.NearestNeighbors",
            url="https://captum.ai/api/influence.html",
        ),
    ),
    docs=(
        "https://captum.ai/api/concept.html",
        "https://captum.ai/api/influence.html",
        "https://captum.ai/tutorials/TCAV_Image",
        "https://captum.ai/tutorials/TracInCP_Tutorial",
    ),
)

# ---------------------------------------------------------------------------
# TCAV
# ---------------------------------------------------------------------------


class TorchLinearClassifier(concept.Classifier if concept else object):  # type: ignore[misc]
    """A Classifier for TCAV trained with plain torch (no scikit-learn).

    TCAV's default classifier wraps scikit-learn's SGDClassifier; the
    interface is three methods: train on (activation, concept id) batches
    and report accuracy, return one weight row per class, and the class ids
    in the same order. The weight row of a concept is its CAV.
    """

    def __init__(self, steps: int = 100, seed: int = 0) -> None:
        self.steps = steps
        self.seed = seed
        self._weights: torch.Tensor | None = None
        self._classes: list[int] = []

    def train_and_eval(
        self, dataloader: DataLoader, test_split_ratio: float = 0.33, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        xs, ys = zip(*dataloader, strict=True)
        x, y = torch.cat(xs).flatten(1), torch.cat(ys)
        classes = y.unique()
        self._classes = classes.tolist()
        index = torch.searchsorted(classes, y)
        g = torch.Generator().manual_seed(self.seed)
        order = torch.randperm(len(x), generator=g)
        n_test = int(len(x) * test_split_ratio)
        test, train = order[:n_test], order[n_test:]
        torch.manual_seed(self.seed)
        linear = nn.Linear(x.shape[1], len(classes))
        optimizer = torch.optim.Adam(linear.parameters(), lr=0.05)
        # TCAV may call this under no_grad; training needs gradients.
        with torch.enable_grad():
            for _ in range(self.steps):
                optimizer.zero_grad()
                nn.functional.cross_entropy(linear(x[train]), index[train]).backward()
                optimizer.step()
        self._weights = linear.weight.detach()
        with torch.no_grad():
            accuracy = (linear(x[test]).argmax(1) == index[test]).float().mean()
        return {"accs": accuracy}

    def weights(self) -> torch.Tensor:
        assert self._weights is not None, "call train_and_eval first"
        return self._weights

    def classes(self) -> list[int]:
        return self._classes


def stripes(n: int, horizontal: bool, seed: int) -> torch.Tensor:
    """Concept images: one to three full-length thin lines, plus noise.

    They are not the bars the model was trained on (thinner, several, full
    width), which is the point of a concept: an idea, not training data.
    """
    g = torch.Generator().manual_seed(seed)
    images = torch.zeros(n, 1, 16, 16)
    for i in range(n):
        for _ in range(int(torch.randint(1, 4, (1,), generator=g))):
            p = int(torch.randint(0, 16, (1,), generator=g))
            if horizontal:
                images[i, 0, p, :] = 1.0
            else:
                images[i, 0, :, p] = 1.0
    return (images + 0.2 * torch.randn(images.shape, generator=g)).clamp(0, 1)


def random_images(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return 0.6 * torch.rand(n, 1, 16, 16, generator=g)


@demo("TCAV: does the model use the concept 'horizontal'?", slow=True, fast={"n_random": 2})
def tcav_scores(
    layers: tuple[str, ...] = ("conv1", "conv2"),
    n_concept: int = 40,
    n_random: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """TCAV score of 'horizontal stripes' and 'vertical stripes' for each class and layer.

    For each concept, a linear classifier separates the layer's activations
    on concept images from those on random images; its weight vector is the
    concept activation vector (CAV). The TCAV score of a class is the share
    of that class's images whose score increases along the CAV (a positive
    directional derivative). Repeating against several random sets shows
    whether a score is stable or noise: a meaningful concept scores near 0
    or 1 against every random set.
    """
    trained = train_shapes(seed=seed)
    model = trained["model"]

    def make(cid: int, name: str, images: torch.Tensor) -> Any:
        # A concept is an id, a name and an iterable of input batches.
        return concept.Concept(cid, name, DataLoader(images, batch_size=20))

    horizontal = make(0, "horizontal stripes", stripes(n_concept, True, seed + 1))
    vertical = make(1, "vertical stripes", stripes(n_concept, False, seed + 2))
    randoms = [
        make(2 + i, f"random {i}", random_images(n_concept, seed + 10 + i)) for i in range(n_random)
    ]
    sets = [[c, r] for c in (horizontal, vertical) for r in randoms]
    scores = {}
    with tempfile.TemporaryDirectory() as tmp, quiet(), one_thread():
        # CAVs and activations are cached under save_path, keyed by model_id.
        tcav = concept.TCAV(
            model, layers=list(layers), classifier=TorchLinearClassifier(seed=seed), save_path=tmp
        )
        for cls, name in enumerate(CLASSES):
            images = trained["x_val"][trained["y_val"] == cls][:16]
            scores[name] = tcav.interpret(images, experimental_sets=sets, target=cls)
        cavs = tcav.compute_cavs(sets)
    rows = []
    for cls_name, result in scores.items():
        for c_name, prefix in (("horizontal", "0-"), ("vertical", "1-")):
            for layer in layers:
                per_random = [
                    float(result[key][layer]["sign_count"][0])
                    for key in result
                    if key.startswith(prefix)
                ]
                rows.append(
                    {
                        "class": cls_name,
                        "concept": c_name,
                        "layer": layer,
                        "TCAV score (mean)": sum(per_random) / len(per_random),
                        "against each random set": per_random,
                    }
                )
    accuracy = [
        {
            "experimental set": key,
            "layer": layer,
            "CAV classifier accuracy": float(cav.stats["accs"]),
        }
        for key, per_layer in cavs.items()
        for layer, cav in per_layer.items()
    ]
    return {
        "rows": rows,
        "cav accuracy": accuracy,
        "concept examples": {
            "horizontal stripes": stripes(4, True, seed + 1)[:, 0],
            "vertical stripes": stripes(4, False, seed + 2)[:, 0],
            "random": random_images(4, seed + 10)[:, 0],
        },
        "TCAV is a ConceptInterpreter": issubclass(concept.TCAV, concept.ConceptInterpreter),
    }


# ---------------------------------------------------------------------------
# Influential examples
# ---------------------------------------------------------------------------


class BruteForceNeighbors(nearest_neighbors.NearestNeighbors if nearest_neighbors else object):  # type: ignore[misc]
    """Exact nearest neighbors by dot product, in plain torch.

    TracInCPFastRandProj's default index is Annoy, an optional dependency.
    For a few hundred training examples a matrix product is exact and fast.
    """

    def setup(self, data: torch.Tensor) -> None:
        self.data = data.flatten(1)

    def get_nearest_neighbors(
        self, query: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores, indices = (query.flatten(1) @ self.data.T).topk(k, dim=1)
        return indices, scores


def _train_with_checkpoints(
    folder: Path, n_flipped: int, seed: int, epochs: int = 30, every: int = 6
) -> dict[str, Any]:
    """Train ShapesCNN with SGD on 128 images, some with a wrong label, saving checkpoints.

    TracIn sums over checkpoints because influence accumulates during
    training: a mislabeled example pulls the model while it is being fit.
    """
    x, y = data.shapes_images(128, noise=0.2, seed=seed)
    g = torch.Generator().manual_seed(seed)
    flipped = torch.randperm(len(y), generator=g)[:n_flipped]
    labels = y.clone()
    labels[flipped] = (y[flipped] + 1) % 3
    torch.manual_seed(seed)
    model = ShapesCNN()
    lr = 0.1
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    checkpoints = []
    for epoch in range(epochs):
        for i in range(0, len(x), 32):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x[i : i + 32]), labels[i : i + 32]).backward()
            optimizer.step()
        if (epoch + 1) % every == 0:
            path = folder / f"epoch{epoch + 1}.pt"
            torch.save(model.state_dict(), path)
            checkpoints.append(str(path))
    model.eval()
    return {
        "model": model,
        "x": x,
        "labels": labels,
        "true": y,
        "flipped": flipped,
        "checkpoints": checkpoints,
        "lr": lr,
    }


def _loader(lr: float):
    def load(model: nn.Module, path: str) -> float:
        # Captum's default loader also reads a "learning_rate" key; plain
        # state dicts are simpler, and TracIn weights each checkpoint by lr.
        model.load_state_dict(torch.load(path, weights_only=True))
        return lr

    return load


@demo("Self-influence finds the mislabeled training examples")
def self_influence(n_flipped: int = 6, seed: int = 0) -> dict[str, Any]:
    """Rank training examples by how much each one influences its own loss.

    A correctly labeled example is easy: its gradient is small once the
    model fits it. A mislabeled one fights the rest of the data, keeps a
    large gradient at every checkpoint, and so has a large self-influence.
    TracInCP uses the gradients of all layers; TracInCPFast only those of the
    final linear layer, computed in closed form from its input and the
    output gradient, which is far cheaper.
    """
    with tempfile.TemporaryDirectory() as tmp, quiet(), one_thread():
        run = _train_with_checkpoints(Path(tmp), n_flipped, seed)
        dataset = TensorDataset(run["x"], run["labels"])
        common = {
            "train_dataset": dataset,
            "checkpoints": run["checkpoints"],
            "checkpoints_load_func": _loader(run["lr"]),
            "batch_size": 32,
        }
        methods = {
            # Per-example gradients by looping inside the batch: the loss
            # must then return one value per example (reduction="none").
            "TracInCP (all layers)": influence.TracInCP(
                run["model"], loss_fn=nn.CrossEntropyLoss(reduction="none"), **common
            ),
            "TracInCPFast (fc only)": influence.TracInCPFast(
                run["model"],
                final_fc_layer="fc",
                loss_fn=nn.CrossEntropyLoss(reduction="sum"),
                **common,
            ),
        }
        rows, scores = [], {}
        flipped = set(run["flipped"].tolist())
        for name, method in methods.items():
            start = time.perf_counter()
            values = method.self_influence()
            seconds = time.perf_counter() - start
            top = values.topk(n_flipped).indices.tolist()
            scores[name] = values
            rows.append(
                {
                    "method": name,
                    "mislabeled among the top": f"{len(flipped & set(top))} of {n_flipped}",
                    "is a TracInCPBase": isinstance(method, influence.TracInCPBase),
                    "is a DataInfluence": isinstance(method, influence.DataInfluence),
                    "seconds": seconds,
                }
            )
    order = scores["TracInCP (all layers)"].argsort(descending=True)
    return {
        "rows": rows,
        "self-influence": scores,
        "mislabeled": sorted(flipped),
        "top images": run["x"][order[:8], 0],
        "top titles": [
            f"#{int(i)} label {CLASSES[int(run['labels'][i])]}"
            + (" (flipped)" if int(i) in flipped else "")
            for i in order[:8]
        ],
    }


@demo("Proponents and opponents of one test image", slow=True, fast={"k": 3})
def proponents_opponents(
    test_index: int = 0, k: int = 4, projection_dim: int = 16, n_flipped: int = 6, seed: int = 0
) -> dict[str, Any]:
    """The training images that most helped (proponents) and hurt (opponents) one prediction.

    TracIn's influence of a training example on a test example is the sum,
    over checkpoints, of learning rate times the dot product of their loss
    gradients. Mislabeled training examples have large gradients and so
    appear among the strongest proponents or opponents of many test images:
    a known property of gradient-based influence, which some variants
    normalise away. TracInCPFastRandProj projects the gradients to a few
    dimensions and looks up neighbours in an index, trading exactness for
    speed on big datasets (`projection_dim=0` here means no projection, and
    then it agrees with TracInCPFast exactly). SimilarityInfluence ignores
    training dynamics and ranks by cosine similarity of activations.
    """
    x_test, y_test = data.shapes_images(16, noise=0.2, seed=seed + 500)
    test = (x_test[test_index : test_index + 1], y_test[test_index : test_index + 1])
    with tempfile.TemporaryDirectory() as tmp, quiet(), one_thread():
        run = _train_with_checkpoints(Path(tmp), n_flipped, seed)
        dataset = TensorDataset(run["x"], run["labels"])
        common = {
            "train_dataset": dataset,
            "checkpoints": run["checkpoints"],
            "checkpoints_load_func": _loader(run["lr"]),
            "batch_size": 32,
        }
        sum_loss = nn.CrossEntropyLoss(reduction="sum")
        tracin = {
            "TracInCP": influence.TracInCP(
                run["model"], loss_fn=nn.CrossEntropyLoss(reduction="none"), **common
            ),
            "TracInCPFast": influence.TracInCPFast(
                run["model"], final_fc_layer="fc", loss_fn=sum_loss, **common
            ),
            "TracInCPFastRandProj": influence.TracInCPFastRandProj(
                run["model"],
                final_fc_layer=run["model"].fc,
                loss_fn=sum_loss,
                nearest_neighbors=BruteForceNeighbors(),
                projection_dim=projection_dim or None,
                seed=seed,
                **common,
            ),
        }
        found: dict[str, dict[str, Any]] = {}
        for name, method in tracin.items():
            pro = method.influence(test, k=k, proponents=True)
            entry = {"proponents": pro.indices[0].tolist(), "scores": pro.influence_scores[0]}
            # The random-projection index only answers proponent queries.
            if name != "TracInCPFastRandProj":
                opp = method.influence(test, k=k, proponents=False)
                entry["opponents"] = opp.indices[0].tolist()
            found[name] = entry
        # Similarity influence stores activations of the training images on
        # disk; two layers are given because captum 0.9.0 fails with one.
        similar = influence.SimilarityInfluence(
            run["model"],
            layers=["avgpool", "fc"],
            influence_src_dataset=run["x"],
            activation_dir=tmp,
            batch_size=32,
        ).influence(test[0], top_k=k)
        indices, values = similar["fc"]
        found["SimilarityInfluence (fc)"] = {
            "proponents": indices[0].tolist(),
            "scores": values[0],
        }
    with torch.no_grad():
        predicted = int(run["model"](test[0]).argmax())
    flipped = set(run["flipped"].tolist())
    exact = set(found["TracInCPFast"]["proponents"])
    agreement = len(exact & set(found["TracInCPFastRandProj"]["proponents"])) / k

    def describe(index: int) -> str:
        label = CLASSES[int(run["labels"][index])]
        return f"#{index} {label}" + (" (flipped)" if index in flipped else "")

    return {
        "test image": test[0][0, 0],
        "test label": CLASSES[int(test[1])],
        "predicted": CLASSES[predicted],
        "found": found,
        "RandProj proponents shared with TracInCPFast": agreement,
        "train images": run["x"][:, 0],
        "descriptions": {i: describe(i) for i in range(len(run["x"]))},
    }
