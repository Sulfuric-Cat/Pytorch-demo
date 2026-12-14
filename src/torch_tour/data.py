"""Small synthetic datasets.

Why synthetic: every topic must run on a CPU in seconds and offline. These
generators are deterministic (they take a seed) so plots and tests are stable.
Real datasets are only loaded by topics that expose an explicit download toggle.
"""

from __future__ import annotations

import math

import torch


def _generator(seed: int) -> torch.Generator:
    # A private Generator keeps the global RNG untouched, so calling a data
    # helper never changes the random numbers of the demo that called it.
    return torch.Generator().manual_seed(seed)


def moons(n: int = 400, noise: float = 0.15, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Two interleaving half circles: the classic non-linear 2-class problem."""
    g = _generator(seed)
    half = n // 2
    t = torch.rand(half, generator=g) * math.pi
    upper = torch.stack([torch.cos(t), torch.sin(t)], dim=1)
    lower = torch.stack([1 - torch.cos(t), 0.5 - torch.sin(t)], dim=1)
    x = torch.cat([upper, lower]) + noise * torch.randn(2 * half, 2, generator=g)
    y = torch.cat([torch.zeros(half), torch.ones(half)]).long()
    return x, y


def spirals(
    n: int = 600, classes: int = 3, noise: float = 0.2, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaved spiral arms: needs a deeper model than moons."""
    g = _generator(seed)
    per = n // classes
    xs, ys = [], []
    for c in range(classes):
        r = torch.linspace(0.05, 1.0, per)
        theta = (
            torch.linspace(0, 4, per)
            + c * 2 * math.pi / classes
            + noise * torch.randn(per, generator=g)
        )
        xs.append(torch.stack([r * torch.sin(theta), r * torch.cos(theta)], dim=1))
        ys.append(torch.full((per,), c))
    return torch.cat(xs), torch.cat(ys).long()


def blobs(
    n: int = 300, classes: int = 3, dim: int = 2, spread: float = 0.6, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussian clusters with centers on a circle (in the first two dimensions)."""
    g = _generator(seed)
    per = n // classes
    angles = torch.arange(classes) * 2 * math.pi / classes
    centers = torch.zeros(classes, dim)
    centers[:, 0], centers[:, 1] = 2 * torch.cos(angles), 2 * torch.sin(angles)
    x = torch.cat(
        [centers[c] + spread * torch.randn(per, dim, generator=g) for c in range(classes)]
    )
    y = torch.arange(classes).repeat_interleave(per)
    return x, y


def regression_1d(
    n: int = 200, noise: float = 0.1, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """A wiggly 1-D function with noise, for curve-fitting demos."""
    g = _generator(seed)
    x = torch.linspace(-3, 3, n).unsqueeze(1)
    y = torch.sin(2 * x) + 0.3 * x + noise * torch.randn(n, 1, generator=g)
    return x, y


def shapes_images(
    n: int = 256, size: int = 16, noise: float = 0.1, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tiny grayscale images of three shapes (0 horizontal bar, 1 vertical bar, 2 square).

    Small enough for a CNN to learn in a second, and simple enough that the
    learned filters are recognisable as edge detectors.
    """
    g = _generator(seed)
    images = torch.zeros(n, 1, size, size)
    labels = torch.randint(0, 3, (n,), generator=g)
    for i, label in enumerate(labels.tolist()):
        r = int(torch.randint(2, size - 6, (1,), generator=g))
        c = int(torch.randint(2, size - 6, (1,), generator=g))
        if label == 0:
            images[i, 0, r : r + 2, 1 : size - 1] = 1.0
        elif label == 1:
            images[i, 0, 1 : size - 1, c : c + 2] = 1.0
        else:
            images[i, 0, r : r + 5, c : c + 5] = 1.0
    images += noise * torch.randn(images.shape, generator=g)
    return images.clamp(0, 1), labels


def sine_wave(
    frequency: float = 440.0, seconds: float = 0.5, sample_rate: int = 8000, harmonics: int = 1
) -> torch.Tensor:
    """A mono waveform of shape (1, samples): a tone plus optional overtones."""
    t = torch.arange(int(seconds * sample_rate)) / sample_rate
    wave = sum(torch.sin(2 * math.pi * frequency * (k + 1) * t) / (k + 1) for k in range(harmonics))
    return (wave / wave.abs().max()).unsqueeze(0)


def moving_square_video(frames: int = 24, size: int = 64) -> torch.Tensor:
    """A uint8 video of shape (frames, 3, size, size): a square crossing a gradient."""
    ramp = torch.linspace(0, 255, size).round().to(torch.uint8)
    video = torch.zeros(frames, 3, size, size, dtype=torch.uint8)
    video[:, 2] = ramp.view(1, 1, size)  # blue gradient left to right
    side = size // 4
    for f in range(frames):
        x = int((size - side) * f / max(frames - 1, 1))
        video[f, 0, size // 2 - side // 2 : size // 2 + side // 2, x : x + side] = 255
    return video


# Which of the seven segments each digit lights, in the order
# top, top-right, bottom-right, bottom, bottom-left, top-left, middle.
_SEGMENTS = (
    (1, 1, 1, 1, 1, 1, 0),
    (0, 1, 1, 0, 0, 0, 0),
    (1, 1, 0, 1, 1, 0, 1),
    (1, 1, 1, 1, 0, 0, 1),
    (0, 1, 1, 0, 0, 1, 1),
    (1, 0, 1, 1, 0, 1, 1),
    (1, 0, 1, 1, 1, 1, 1),
    (1, 1, 1, 0, 0, 0, 0),
    (1, 1, 1, 1, 1, 1, 1),
    (1, 1, 1, 1, 0, 1, 1),
)


def segment_digits(
    n: int = 512, size: int = 16, noise: float = 0.2, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grayscale seven-segment digits 0 to 9, shape (n, 1, size, size), labels (n,).

    An offline stand-in for MNIST with ten classes. Each digit gets a random
    position, width and height, so a network has to recognise the arrangement
    of strokes rather than memorise pixels; some digits differ by one segment
    (8 and 0, 8 and 9, 7 and 1), which gives a confusion matrix something to show.
    """
    if size < 12:
        raise ValueError("size must be at least 12 to fit a digit")
    g = _generator(seed)
    images = torch.zeros(n, 1, size, size)
    labels = torch.randint(0, 10, (n,), generator=g)
    for i, label in enumerate(labels.tolist()):
        width = int(torch.randint(5, size // 2 + 1, (1,), generator=g))
        height = int(torch.randint(size // 2 + 2, size - 2, (1,), generator=g))
        top = int(torch.randint(1, size - height, (1,), generator=g))
        left = int(torch.randint(1, size - width, (1,), generator=g))
        bottom, right, middle = top + height - 1, left + width - 1, top + (height - 1) // 2
        top_on, tr, br, bottom_on, bl, tl, middle_on = _SEGMENTS[label]
        canvas = images[i, 0]
        if top_on:
            canvas[top, left : right + 1] = 1.0
        if middle_on:
            canvas[middle, left : right + 1] = 1.0
        if bottom_on:
            canvas[bottom, left : right + 1] = 1.0
        if tl:
            canvas[top : middle + 1, left] = 1.0
        if tr:
            canvas[top : middle + 1, right] = 1.0
        if bl:
            canvas[middle : bottom + 1, left] = 1.0
        if br:
            canvas[middle : bottom + 1, right] = 1.0
    images += noise * torch.randn(images.shape, generator=g)
    return images.clamp(0, 1), labels
