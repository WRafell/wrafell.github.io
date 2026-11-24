"""Generate the paper-texture background tiles.

Run from the repo root:
    python _tools/make_paper.py
Requires Pillow and NumPy. Outputs go to assets/images/.

The sheet is a height field, fine tooth plus faint pressed-in fibres, lit from
the top left. Everything wraps, so the tile is seamless. Only the shading is
stored (as alpha), so the paper colour stays in assets/css/main.css.
"""

from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path("assets/images")

SHADOW = (92, 78, 70)     # light theme: warm grey shadows on near-white paper
IVORY = (243, 235, 221)   # dark theme: ivory highlights on near-black paper

SIZE = 512
LEVELS = 6                # alpha steps; keeps the PNG small


def band_noise(size, rng, shortest, longest):
    """Periodic 2D pink noise limited to a band of wavelengths (px), unit std."""
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size)))
    amp = np.zeros_like(f)
    keep = (f >= 1 / longest) & (f <= 1 / shortest)
    amp[keep] = 1 / f[keep]
    spectrum = amp * np.exp(2j * np.pi * rng.random((size, size)))
    field = np.real(np.fft.ifft2(spectrum))
    return (field - field.mean()) / field.std()


def fibres(size, rng, count, length):
    """Short, gently curved strands laid at random; drawn modulo the tile so they wrap."""
    field = np.zeros((size, size))
    for _ in range(count):
        steps = int(rng.uniform(0.5, 1.5) * length * 2)
        angle = rng.uniform(0, 2 * np.pi) + np.cumsum(rng.normal(0, 0.05, steps))
        x = rng.uniform(0, size) + np.cumsum(np.cos(angle)) * 0.5
        y = rng.uniform(0, size) + np.cumsum(np.sin(angle)) * 0.5
        weight = np.sin(np.linspace(0, np.pi, steps)) * rng.uniform(0.4, 1)
        np.maximum.at(field, (y.astype(int) % size, x.astype(int) % size), weight)
    return blur(field, 0.8)


def blur(field, sigma):
    """Periodic Gaussian blur."""
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(field.shape[1]), np.fft.fftfreq(field.shape[0])))
    return np.real(np.fft.ifft2(np.fft.fft2(field) * np.exp(-2 * (np.pi * sigma * f) ** 2)))


def relief(seed=7):
    """Paper surface lit from the top left: positive is lit, negative is in shadow; unit std."""
    rng = np.random.default_rng(seed)
    height = (
        band_noise(SIZE, rng, 3, 16)
        + 0.6 * band_noise(SIZE, rng, 16, 64)
        + 2.2 * fibres(SIZE, rng, count=260, length=34)
    )
    light = height - np.roll(height, (1, 1), axis=(0, 1))
    return (light - light.mean()) / light.std()


def paper_tile(name, rgb, shade, strength, peak):
    """Store max(shade, 0) as the opacity of `rgb`, capped at `peak`."""
    level = np.round(np.clip(shade * strength / peak, 0, 1) * LEVELS).astype(np.uint8)
    img = Image.fromarray(level)
    img.putpalette(list(rgb) * (LEVELS + 1))  # one colour; tRNS below sets each step's alpha
    steps = bytes(round(i / LEVELS * peak * 255) for i in range(LEVELS + 1))
    img.save(OUT / name, optimize=True, transparency=steps)


if __name__ == "__main__":
    surface = relief()
    paper_tile("paper-light.png", SHADOW, -surface, strength=0.022, peak=0.06)
    paper_tile("paper-dark.png", IVORY, surface, strength=0.014, peak=0.04)
