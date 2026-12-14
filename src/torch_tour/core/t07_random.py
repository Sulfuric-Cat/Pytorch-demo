"""core/07 · Random numbers and reproducibility.

Initial weights, dropout masks, data shuffling and augmentation all draw from
a pseudo-random stream. Knowing which stream a call reads, and how to pin it,
is the difference between "the run that worked" and a run you can repeat. This
topic shows every sampler, the generator objects behind them, low-discrepancy
(Sobol) points, and the switches that make whole programs deterministic.

Docs: https://docs.pytorch.org/docs/2.15/torch.html#generators
      https://docs.pytorch.org/docs/2.15/torch.html#random-sampling
      https://docs.pytorch.org/docs/2.15/random.html
      https://docs.pytorch.org/docs/2.15/notes/randomness.html
      https://docs.pytorch.org/docs/2.15/deterministic.html
"""

from __future__ import annotations

import itertools
import warnings
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info

from torch_tour.env import pick_device
from torch_tour.registry import Api, Topic, demo

TOPIC = Topic(
    id="core/07",
    title="Random numbers and reproducibility",
    summary=(
        "Generators and seeds, every sampling function as a histogram, Sobol points "
        "versus uniform points, and the flags that make a program repeat itself exactly."
    ),
    apis=(
        # --- generators ---
        Api("torch.Generator"),
        Api("torch.Generator.manual_seed"),
        Api("torch.Generator.seed"),
        Api("torch.Generator.initial_seed"),
        Api("torch.Generator.get_state"),
        Api("torch.Generator.set_state"),
        Api("torch.Generator.clone_state"),
        Api("torch.Generator.device"),
        # --- the global generator ---
        Api("torch.manual_seed"),
        Api("torch.seed"),
        Api("torch.initial_seed"),
        Api("torch.get_rng_state"),
        Api("torch.set_rng_state"),
        Api("torch.random.fork_rng"),
        Api("torch.random.thread_safe_generator"),
        # --- samplers that create a tensor ---
        Api("torch.rand"),
        Api("torch.rand_like"),
        Api("torch.randn"),
        Api("torch.randn_like"),
        Api("torch.randint"),
        Api("torch.randint_like"),
        Api("torch.randperm"),
        Api("torch.normal"),
        Api("torch.bernoulli"),
        Api("torch.multinomial"),
        Api("torch.poisson"),
        Api("torch.binomial"),
        # --- samplers that overwrite a tensor ---
        Api("torch.Tensor.normal_"),
        Api("torch.Tensor.uniform_"),
        Api("torch.Tensor.exponential_"),
        Api("torch.Tensor.geometric_"),
        Api("torch.Tensor.cauchy_"),
        Api("torch.Tensor.log_normal_"),
        Api("torch.Tensor.random_"),
        Api("torch.Tensor.bernoulli_"),
        # --- quasi-random ---
        Api("torch.quasirandom.SobolEngine"),
        Api("torch.quasirandom.SobolEngine.draw"),
        Api("torch.quasirandom.SobolEngine.draw_base2"),
        Api("torch.quasirandom.SobolEngine.fast_forward"),
        Api("torch.quasirandom.SobolEngine.reset"),
        # --- reproducibility ---
        Api("torch.utils.data.DataLoader"),
        Api("torch.utils.data.get_worker_info"),
        Api("torch.use_deterministic_algorithms"),
        Api("torch.are_deterministic_algorithms_enabled"),
        Api("torch.is_deterministic_algorithms_warn_only_enabled"),
        Api("torch.set_deterministic_debug_mode"),
        Api("torch.get_deterministic_debug_mode"),
        Api("torch.utils.deterministic.fill_uninitialized_memory"),
        Api("torch.backends.cudnn.deterministic"),
        Api("torch.backends.cudnn.benchmark"),
    ),
    docs=(
        "https://docs.pytorch.org/docs/2.15/notes/randomness.html",
        "https://docs.pytorch.org/docs/2.15/random.html",
        "https://docs.pytorch.org/docs/2.15/deterministic.html",
        "https://docs.pytorch.org/docs/2.15/generated/torch.quasirandom.SobolEngine.html",
        "https://docs.pytorch.org/docs/2.15/backends.html#torch-backends-cudnn",
    ),
)


@demo("torch.Generator: a random stream you own")
def generator_basics(seed: int = 42, n: int = 4) -> dict[str, Any]:
    """Seed, snapshot, rewind and clone a generator.

    A generator is a small state machine. Every sampler advances the state of
    the generator it is given, so two generators with the same state produce
    the same numbers no matter what the rest of the program does.
    """
    g = torch.Generator().manual_seed(seed)
    first = torch.rand(n, generator=g)

    # A snapshot of the full internal state (for the CPU Mersenne Twister this
    # is a few kilobytes, far more than the seed).
    state = g.get_state()
    second = torch.rand(n, generator=g)
    # Rewinding replays the stream from the snapshot: useful to resume a
    # training run in the middle of an epoch with the same shuffling.
    g.set_state(state)
    replay = torch.rand(n, generator=g)

    # An independent copy that continues from the same point.
    twin = g.clone_state()
    from_g, from_twin = torch.rand(n, generator=g), torch.rand(n, generator=twin)

    # seed() picks a seed from the operating system's entropy and returns it,
    # so even an "unseeded" run can log the number that reproduces it.
    fresh = torch.Generator()
    entropy_seed = fresh.seed()

    # A generator lives on one device and only serves samplers on that device.
    device = pick_device()
    on_device = torch.Generator(device=device).manual_seed(seed)
    return {
        "first draw": first,
        "second draw": second,
        "after set_state(snapshot)": replay,
        "replay equals second draw": bool(torch.equal(replay, second)),
        "clone_state() twin draws the same": bool(torch.equal(from_g, from_twin)),
        "g.initial_seed()": g.initial_seed(),
        "state tensor": f"{tuple(state.shape)} {state.dtype}",
        "seed() from OS entropy": entropy_seed,
        "fresh.initial_seed() == that seed": fresh.initial_seed() == entropy_seed,
        "g.device": str(g.device),
        f"Generator(device='{device.type}') draw": torch.rand(
            n, generator=on_device, device=device
        ).cpu(),
    }


@demo("The global generator: torch.manual_seed and friends")
def global_rng(seed: int = 0, n: int = 3) -> dict[str, Any]:
    """Samplers called without `generator=` read one process-wide stream.

    That is convenient and fragile: any extra random call anywhere (a new
    dropout layer, a library that samples internally) shifts every number that
    comes after it.
    """
    saved = torch.get_rng_state()
    try:
        torch.manual_seed(seed)
        a = torch.rand(n)
        b = torch.rand(n)  # continues the stream: different numbers

        torch.manual_seed(seed)
        a_again = torch.rand(n)

        # The same snapshot/rewind as Generator.get_state, for the global stream.
        snapshot = torch.get_rng_state()
        c = torch.rand(n)
        torch.set_rng_state(snapshot)
        c_again = torch.rand(n)

        # One unrelated draw in between and the "same" code gives other numbers.
        torch.manual_seed(seed)
        torch.rand(1)
        shifted = torch.rand(n)

        initial = torch.initial_seed()
        # torch.seed() reseeds from OS entropy and returns the seed it chose.
        entropy = torch.seed()
        return {
            "rand after manual_seed(seed)": a,
            "next rand": b,
            "rand after manual_seed(seed) again": a_again,
            "same seed, same numbers": bool(torch.equal(a, a_again)),
            "set_rng_state replays": bool(torch.equal(c, c_again)),
            "after one extra rand(1)": shifted,
            "extra call shifted the stream": not torch.equal(a, shifted),
            "torch.initial_seed()": initial,
            "torch.seed() returned": entropy,
            "torch.initial_seed() afterwards == that": torch.initial_seed() == entropy,
            # The global stream is this object; it can be passed as generator= too.
            "torch.default_generator.device": str(torch.default_generator.device),
        }
    finally:
        # The demo reseeded the stream every other notebook cell shares.
        torch.set_rng_state(saved)


@demo("fork_rng: random code that leaves no trace")
def fork_rng_isolation(seed: int = 1, n: int = 3) -> dict[str, Any]:
    """Run random code inside `torch.random.fork_rng()` without moving the global stream.

    Evaluation code or a debugging probe in the middle of training should not
    change what training samples next. fork_rng saves the global state on entry
    and restores it on exit (for the CPU and, when present, every accelerator).
    """
    saved = torch.get_rng_state()
    try:
        torch.manual_seed(seed)
        undisturbed = torch.rand(n)

        torch.manual_seed(seed)
        with torch.random.fork_rng():
            # Reseeding and sampling in here is invisible outside.
            torch.manual_seed(12345)
            inside = torch.rand(n)
        with_fork = torch.rand(n)

        torch.manual_seed(seed)
        torch.manual_seed(12345)
        torch.rand(n)
        without_fork = torch.rand(n)
        return {
            "next numbers, nothing in between": undisturbed,
            "drawn inside fork_rng": inside,
            "next numbers after the fork_rng block": with_fork,
            "stream untouched by the block": bool(torch.equal(undisturbed, with_fork)),
            "same code without fork_rng": without_fork,
            "stream changed without it": not torch.equal(undisturbed, without_fork),
        }
    finally:
        torch.set_rng_state(saved)


@demo("Samplers that create a tensor")
def sampler_gallery(n: int = 5000, seed: int = 0) -> dict[str, torch.Tensor]:
    """Draw `n` numbers from every function in "Random sampling" that returns a new tensor."""
    g = torch.Generator().manual_seed(seed)
    like = torch.empty(n)
    # Three categories with unequal weights; multinomial normalizes them itself.
    weights = torch.tensor([1.0, 3.0, 6.0])
    return {
        "rand(n)  uniform on [0, 1)": torch.rand(n, generator=g),
        # The *_like functions copy shape, dtype and device from a tensor.
        "rand_like(x)": torch.rand_like(like, generator=g),
        "randn(n)  normal(0, 1)": torch.randn(n, generator=g),
        "randn_like(x)": torch.randn_like(like, generator=g),
        # The upper bound is exclusive, as with Python's range.
        "randint(0, 10, (n,))": torch.randint(0, 10, (n,), generator=g).float(),
        "randint_like(x, 10)": torch.randint_like(like, 10, generator=g),
        # A permutation holds every integer once, so its histogram is exactly flat.
        "randperm(n)": torch.randperm(n, generator=g).float(),
        "normal(2.0, 0.5, (n,))": torch.normal(2.0, 0.5, (n,), generator=g),
        # mean and std may be tensors: one distribution per element.
        "normal(means, stds)  two halves": torch.normal(
            torch.cat([torch.full((n // 2,), -2.0), torch.full((n - n // 2,), 2.0)]),
            torch.cat([torch.full((n // 2,), 0.3), torch.full((n - n // 2,), 1.0)]),
            generator=g,
        ),
        # The input holds one probability per output element.
        "bernoulli(p=0.3)": torch.bernoulli(torch.full((n,), 0.3), generator=g),
        "multinomial(weights 1:3:6)": torch.multinomial(
            weights, n, replacement=True, generator=g
        ).float(),
        "poisson(rate=4)": torch.poisson(torch.full((n,), 4.0), generator=g),
        "binomial(count=10, prob=0.3)": torch.binomial(
            torch.full((n,), 10.0), torch.full((n,), 0.3), generator=g
        ),
    }


@demo("Samplers that overwrite a tensor in place")
def inplace_sampler_gallery(n: int = 5000, seed: int = 0) -> dict[str, torch.Tensor]:
    """Fill an existing tensor from each in-place sampler.

    These are what `torch.nn.init` uses under the hood: the tensor (often a
    parameter) keeps its shape, dtype and device, only its values change.
    """
    g = torch.Generator().manual_seed(seed)
    new = lambda: torch.empty(n)  # noqa: E731  (a fresh buffer for each sampler)
    return {
        "normal_(mean=0, std=1)": new().normal_(0.0, 1.0, generator=g),
        "uniform_(-1, 1)": new().uniform_(-1.0, 1.0, generator=g),
        "exponential_(lambd=1.5)": new().exponential_(1.5, generator=g),
        # Number of Bernoulli trials up to and including the first success: starts at 1.
        "geometric_(p=0.3)": new().geometric_(0.3, generator=g),
        # Heavy tails: single samples can be thousands of units from the median.
        "cauchy_(median=0, sigma=1)": new().cauchy_(0.0, 1.0, generator=g),
        "log_normal_(mean=0, std=0.5)": new().log_normal_(0.0, 0.5, generator=g),
        # Uniform integers in [from, to), stored in the tensor's own dtype.
        "random_(0, 10)": new().random_(0, 10, generator=g),
        "bernoulli_(p=0.7)": new().bernoulli_(0.7, generator=g),
    }


@demo("multinomial and randperm: sampling indices")
def index_sampling(
    num_samples: int = 2, replacement: bool = False, seed: int = 0, trials: int = 2000
) -> dict[str, Any]:
    """Draw category indices with and without replacement.

    This is how a language model picks its next token (one draw from the
    predicted probabilities) and how samplers pick data points.
    """
    g = torch.Generator().manual_seed(seed)
    probs = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.0])
    one_draw = torch.multinomial(probs, num_samples, replacement=replacement, generator=g)

    # Repeating the draw many times shows the frequencies. A 2-D input is a
    # batch of distributions, so all trials are one call.
    batch = torch.multinomial(
        probs.expand(trials, -1), num_samples, replacement=replacement, generator=g
    )
    first_pick = torch.bincount(batch[:, 0], minlength=len(probs)) / trials
    any_pick = torch.bincount(batch.flatten(), minlength=len(probs)) / batch.numel()

    # The docs require num_samples <= number of non-zero entries when drawing
    # without replacement. This build does not check that: asking for 5 of the
    # 4 possible categories returns the zero-probability index as the last pick.
    too_many = torch.multinomial(probs, 5, replacement=False, generator=g)
    return {
        "probs": probs,
        "one draw": one_draw,
        "has duplicates": one_draw.unique().numel() < one_draw.numel(),
        # The first pick always follows probs.
        "frequency of each index as first pick": first_pick,
        # Without replacement later picks are forced towards the rarer
        # categories, so overall frequencies are flatter than probs.
        "frequency over all picks": any_pick,
        "index 4 (probability 0) ever drawn": bool((batch == 4).any()),
        "5 draws without replacement from 4 possible": too_many,
        "randperm(8)": torch.randperm(8, generator=g),
    }


def _l2_star_discrepancy(points: torch.Tensor) -> float:
    """Warnock's closed form for the L2-star discrepancy of points in [0, 1)^d.

    It measures how far the fraction of points inside each box anchored at the
    origin is from the box's volume, averaged over all boxes. Lower is more even.
    """
    x = points.double()
    n, d = x.shape
    term1 = 3.0**-d
    term2 = ((1 - x**2) / 2).prod(dim=1).sum() * 2 / n
    pair_max = torch.maximum(x[:, None, :], x[None, :, :])
    term3 = (1 - pair_max).prod(dim=2).sum() / n**2
    return float((term1 - term2 + term3).clamp_min(0).sqrt())


@demo("Sobol points versus uniform random points")
def sobol_vs_uniform(n: int = 256, scramble: bool = True, seed: int = 0) -> dict[str, Any]:
    """`n` points in the unit square from `SobolEngine` and from `torch.rand`.

    Independent uniform points clump and leave holes by chance. A Sobol sequence
    places each new point where earlier points left a gap, which is why it is
    used for hyperparameter search and numerical integration.
    """
    g = torch.Generator().manual_seed(seed)
    uniform = torch.rand(n, 2, generator=g)

    # scramble=True randomizes the sequence (keeping its evenness), which removes
    # the point at exactly (0, 0) and makes error estimates over seeds possible.
    engine = torch.quasirandom.SobolEngine(dimension=2, scramble=scramble, seed=seed)
    sobol = engine.draw(n)

    # The balance guarantee holds for the first 2**m points, so draw_base2(m)
    # is the safe way to ask for a sample size.
    engine.reset()
    base2 = engine.draw_base2(4)
    # A 4x4 grid gets exactly one of the first 16 points per cell.
    cells = (base2 * 4).long()
    per_cell = torch.bincount(cells[:, 0] * 4 + cells[:, 1], minlength=16)

    # fast_forward(k) skips k points without computing them, so parallel
    # workers can each take their own slice of one sequence.
    engine.reset()
    engine.fast_forward(n - 2)
    tail = engine.draw(2)

    grid = 8
    count = lambda p: torch.bincount(  # noqa: E731
        (p[:, 0] * grid).long() * grid + (p[:, 1] * grid).long(), minlength=grid * grid
    )
    return {
        "uniform": uniform,
        "sobol": sobol,
        "L2-star discrepancy (lower = more even)": {
            "uniform": _l2_star_discrepancy(uniform),
            "sobol": _l2_star_discrepancy(sobol),
        },
        f"empty cells of an {grid}x{grid} grid": {
            "uniform": int((count(uniform) == 0).sum()),
            "sobol": int((count(sobol) == 0).sum()),
        },
        "first 16 points: points per cell of a 4x4 grid": per_cell.tolist(),
        "fast_forward(n - 2) then draw(2) equals the last two points": bool(
            torch.equal(tail, sobol[-2:])
        ),
    }


@demo("Quasi-Monte Carlo: integration error against sample size")
def sobol_integration(
    max_power: int = 12, dimension: int = 5, repeats: int = 20, seed: int = 0
) -> dict[str, Any]:
    """Estimate an integral over the unit cube with 2**m points, m = 4..max_power.

    The integrand is prod(1 + (x_i - 0.5)), whose exact integral is 1. Plain
    Monte Carlo error falls like 1/sqrt(n); for a smooth integrand like this
    one scrambled Sobol falls like 1/n or faster, so the gap widens as n grows.
    """
    f = lambda x: (1 + (x - 0.5)).prod(dim=-1)  # noqa: E731
    g = torch.Generator().manual_seed(seed)
    sizes = [2**m for m in range(4, max_power + 1)]
    errors: dict[str, list[float]] = {"uniform (torch.rand)": [], "scrambled Sobol": []}
    for n in sizes:
        mc, qmc = [], []
        # Root-mean-square error over several seeds: one run would be too noisy
        # to compare the two slopes.
        for r in range(repeats):
            x = torch.rand(n, dimension, generator=g, dtype=torch.float64)
            mc.append((f(x).mean() - 1) ** 2)
            engine = torch.quasirandom.SobolEngine(dimension, scramble=True, seed=seed + r)
            q = engine.draw(n, dtype=torch.float64)
            qmc.append((f(q).mean() - 1) ** 2)
        errors["uniform (torch.rand)"].append(float(torch.stack(mc).mean().sqrt()))
        errors["scrambled Sobol"].append(float(torch.stack(qmc).mean().sqrt()))
    return {"n": sizes, "rms error": errors}


@demo("What 'same seed, same numbers' does and does not promise")
def reproducibility(seed: int = 0) -> dict[str, Any]:
    """The guarantees of a seeded generator, and three ways to lose them."""
    g = torch.Generator()
    draw = lambda fn, *a, **k: fn(*a, generator=g.manual_seed(seed), **k)  # noqa: E731

    whole = draw(torch.rand, 4)
    g.manual_seed(seed)
    halves = torch.cat([torch.rand(2, generator=g), torch.rand(2, generator=g)])

    # Pitfall 1: the mapping from stream to values depends on the sampler and,
    # for some samplers, on the size. On CPU randn switches to a vectorized
    # routine at 16 elements, so randn(16)[:4] is not randn(15)[:4].
    randn_15, randn_16 = draw(torch.randn, 15), draw(torch.randn, 16)

    # Pitfall 2: the order of calls. Swapping two draws swaps their values.
    g.manual_seed(seed)
    w1, _b1 = torch.rand(2, generator=g), torch.rand(2, generator=g)
    g.manual_seed(seed)
    b2, w2 = torch.rand(2, generator=g), torch.rand(2, generator=g)

    # Pitfall 3: shuffling. A DataLoader draws its permutation from the global
    # stream unless it is given its own generator; with one, the order no
    # longer depends on whatever else the program sampled before.
    data = list(range(8))
    order = lambda s: [  # noqa: E731
        int(i)
        for batch in DataLoader(
            data, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(s)
        )
        for i in batch
    ]
    return {
        "rand(4)": whole,
        "rand(2) then rand(2)": halves,
        "splitting one rand call keeps the values": bool(torch.equal(whole, halves)),
        "randn(15)[:4]": randn_15[:4],
        "randn(16)[:4]": randn_16[:4],
        "randn(15) and randn(16) start the same": bool(torch.equal(randn_15[:4], randn_16[:4])),
        "same values when the draw order is swapped": bool(torch.equal(w1, w2)),
        "the first draw got the same values either way": bool(torch.equal(w1, b2)),
        f"DataLoader order, generator seed {seed}": order(seed),
        f"DataLoader order, generator seed {seed} again": order(seed),
        f"DataLoader order, generator seed {seed + 1}": order(seed + 1),
        # Results are only promised to repeat on the same device, platform and
        # PyTorch release: CPU and CUDA generators are different algorithms.
        "numbers also depend on": "sampler, dtype, device, platform and PyTorch release",
    }


class WorkerNoise(Dataset):
    """A dataset whose items report which worker made them and one random number.

    Defined at module level because worker processes started with the "spawn"
    method (the only one on Windows) import the dataset by name.
    """

    def __init__(self, length: int = 8) -> None:
        self.length = length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[int, int, int, int]:
        info = get_worker_info()  # None in the main process
        worker, worker_seed = (info.id, info.seed) if info is not None else (-1, -1)
        return index, worker, worker_seed, int(torch.randint(0, 1000, ()))


@demo("DataLoader workers: one seed per worker", slow=True, fast={"num_workers": 2})
def dataloader_worker_seeds(num_workers: int = 2, seed: int = 0) -> dict[str, Any]:
    """Random numbers drawn inside DataLoader workers, for two runs with one seed.

    Each worker is a separate process with its own global stream. The loader
    draws a base seed from its `generator` and seeds worker k with base + k, so
    augmentations differ between workers yet repeat from run to run.
    """

    def run(loader_seed: int) -> list[dict[str, int]]:
        loader = DataLoader(
            WorkerNoise(),
            batch_size=2,
            num_workers=num_workers,
            # Without this the base seed comes from the global stream, and the
            # run is only reproducible if nothing else touched that stream.
            generator=torch.Generator().manual_seed(loader_seed),
        )
        rows = []
        for index, worker, worker_seed, number in loader:
            for i in range(len(index)):
                rows.append(
                    {
                        "item": int(index[i]),
                        "worker": int(worker[i]),
                        "worker seed": int(worker_seed[i]),
                        "randint drawn in worker": int(number[i]),
                    }
                )
        return rows

    first, second, other = run(seed), run(seed), run(seed + 1)
    seeds = sorted({row["worker seed"] for row in first})
    return {
        "items": first,
        "second run with the same loader seed is identical": first == second,
        "another loader seed gives other numbers": first != other,
        "worker seeds are consecutive (base + worker id)": all(
            b - a == 1 for a, b in itertools.pairwise(seeds)
        ),
        # Thread-based workers share one process, so they cannot each own the
        # global stream; thread_safe_generator() hands them a per-thread
        # generator and returns None everywhere else (as here).
        "torch.random.thread_safe_generator() in the main process": str(
            torch.random.thread_safe_generator()
        ),
    }


def _nondeterministic_op() -> torch.Tensor:
    # put_ with repeated indices and accumulate=False: which of the two writes
    # wins is unspecified, so PyTorch has no deterministic implementation.
    return torch.zeros(3).put_(torch.tensor([0, 0]), torch.tensor([1.0, 2.0]), accumulate=False)


@demo("Deterministic algorithms: error, warn or allow")
def deterministic_algorithms() -> dict[str, Any]:
    """Ask PyTorch to refuse operations whose result can differ between runs.

    Seeds fix the random numbers, but some kernels are nondeterministic for
    other reasons (parallel scatter order, cuDNN algorithm choice).
    `torch.use_deterministic_algorithms(True)` selects deterministic variants
    where they exist and raises where they do not.
    """
    saved_mode = torch.get_deterministic_debug_mode()
    out: dict[str, Any] = {
        "enabled by default": torch.are_deterministic_algorithms_enabled(),
        "debug mode by default (0=default, 1=warn, 2=error)": saved_mode,
    }
    try:
        torch.use_deterministic_algorithms(True)
        out["after use_deterministic_algorithms(True): enabled"] = (
            torch.are_deterministic_algorithms_enabled()
        )
        try:
            _nondeterministic_op()
            out["put_ with accumulate=False"] = "ran"
        except RuntimeError as err:
            out["put_ with accumulate=False"] = "RuntimeError: " + str(err).split(". ")[0]

        # warn_only=True is for finding every offending op in one run instead
        # of fixing them one crash at a time.
        torch.use_deterministic_algorithms(True, warn_only=True)
        out["warn_only: is_deterministic_algorithms_warn_only_enabled()"] = (
            torch.is_deterministic_algorithms_warn_only_enabled()
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _nondeterministic_op()
        out["warn_only: put_ gave"] = f"{caught[0].category.__name__} and ran"

        # The debug mode is the same switch under another name: it accepts
        # "default", "warn", "error" or 0, 1, 2.
        modes = {}
        for mode in ("default", "warn", "error"):
            torch.set_deterministic_debug_mode(mode)
            modes[mode] = {
                "get_deterministic_debug_mode()": torch.get_deterministic_debug_mode(),
                "enabled": torch.are_deterministic_algorithms_enabled(),
                "warn only": torch.is_deterministic_algorithms_warn_only_enabled(),
            }
        out["set_deterministic_debug_mode"] = modes
    finally:
        # Process-wide flag: leaving it on would make unrelated demos raise.
        torch.set_deterministic_debug_mode(saved_mode)
    out["restored: enabled"] = torch.are_deterministic_algorithms_enabled()
    return out


@demo("Uninitialized memory and the cuDNN flags")
def uninitialized_memory() -> dict[str, Any]:
    """What `torch.empty` holds in deterministic mode, and the two cuDNN switches.

    `torch.empty` returns whatever bytes were in the allocation. Code that
    accidentally reads them behaves differently on every run, so deterministic
    mode fills such memory with a recognizable value instead (at some cost).
    """
    saved_mode = torch.get_deterministic_debug_mode()
    saved_fill = torch.utils.deterministic.fill_uninitialized_memory
    try:
        torch.use_deterministic_algorithms(True)
        filled_float = torch.empty(3)
        filled_int = torch.empty(3, dtype=torch.int32)
        resized = torch.empty(0).resize_(3)
        # Opting out keeps deterministic algorithms but skips the fill, for
        # programs that are sure they never read uninitialized values.
        torch.utils.deterministic.fill_uninitialized_memory = False
        unfilled = torch.empty(3)
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = saved_fill
        torch.set_deterministic_debug_mode(saved_mode)
    return {
        "fill_uninitialized_memory default": saved_fill,
        # Floats become NaN so that any use poisons the result visibly.
        "deterministic: torch.empty(3)": filled_float,
        # Integers become the largest value of the dtype.
        "deterministic: torch.empty(3, dtype=int32)": filled_int,
        "deterministic: torch.empty(0).resize_(3)": resized,
        # Whatever the allocator handed out: may differ on every run.
        "with fill_uninitialized_memory=False: torch.empty(3)": str(unfilled.tolist()),
        # cuDNN flags only act on CUDA convolutions; reading them is safe anywhere.
        # deterministic=True restricts cuDNN to deterministic convolution algorithms.
        "torch.backends.cudnn.deterministic": torch.backends.cudnn.deterministic,
        # benchmark=True times several algorithms per input shape and keeps the
        # fastest: quicker, but the choice can differ between runs.
        "torch.backends.cudnn.benchmark": torch.backends.cudnn.benchmark,
        "torch.backends.cudnn.is_available()": torch.backends.cudnn.is_available(),
    }
