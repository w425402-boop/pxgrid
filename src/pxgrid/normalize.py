"""Resampling helpers that respect a pixel grid instead of smoothing it away."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .audit import chromatic_pixels

RESAMPLERS: dict[str, int] = {
    "lanczos": Image.Resampling.LANCZOS,
    "box": Image.Resampling.BOX,
    "bilinear": Image.Resampling.BILINEAR,
    "nearest": Image.Resampling.NEAREST,
}


#: One 1080p frame, the default export target for a 16:9 video timeline.
FULL_HD = (1920, 1080)


@dataclass(frozen=True)
class Guard:
    """Saturated-colour survival across one processing step."""

    before: int
    after: int

    @property
    def kept(self) -> bool:
        return self.before == 0 or self.after > 0

    @property
    def lost(self) -> int:
        return max(0, self.before - self.after)

    def __str__(self) -> str:
        return f"{self.before} -> {self.after} chromatic px"


def to_size(
    img: Image.Image,
    size: tuple[int, int] = FULL_HD,
    resample: str = "lanczos",
) -> Image.Image:
    """Resample once, to the final size. Never leave this to the editor."""
    if resample not in RESAMPLERS:
        raise ValueError(f"unknown resample {resample!r}; pick one of {sorted(RESAMPLERS)}")
    if img.size == size:
        return img.copy()
    return img.convert("RGB").resize(size, RESAMPLERS[resample])


def snap_grid(
    img: Image.Image,
    base_width: int = 480,
    size: tuple[int, int] = FULL_HD,
    aspect: tuple[int, int] = (16, 9),
) -> Image.Image:
    """Collapse to ``base_width`` with area averaging, then upscale by whole steps.

    The downscale uses BOX (area average) rather than NEAREST: point sampling a
    non-grid source produces uneven block widths, which reads as noise. The
    upscale is NEAREST by an integer factor, so every block becomes an exact
    square. Palette quantisation is deliberately not applied — see
    :func:`quantize` for why.
    """
    if base_width < 1:
        raise ValueError("base_width must be >= 1")

    aw, ah = aspect
    base_h = max(1, round(base_width * ah / aw))
    small = img.convert("RGB").resize((base_width, base_h), Image.Resampling.BOX)

    step = max(1, round(size[0] / base_width))
    target = (base_width * step, base_h * step)
    out = small.resize(target, Image.Resampling.NEAREST)
    return out if out.size == size else out.resize(size, Image.Resampling.NEAREST)


def quantize(
    img: Image.Image,
    colors: int = 64,
    *,
    dither: bool = False,
    chroma_min: int = 60,
    value_min: int = 90,
) -> tuple[Image.Image, Guard]:
    """Reduce to a palette, and report whether a saturated accent survived.

    Measured behaviour worth knowing before you reach for this: on a
    pixel-styled illustration, median-cut to 48 or 64 colours can delete a
    small saturated accent outright — a red notebook, a traffic light, a neon
    sign. The colour is a few hundred pixels of a 50k-colour image, and the
    quantiser spends its palette on the large flat areas instead.

    Return the :class:`Guard` with the image and check ``.kept``.
    """
    if colors < 2:
        raise ValueError("colors must be >= 2")

    rgb = img.convert("RGB")
    a = np.asarray(rgb)
    before = chromatic_pixels(a, chroma_min, value_min)

    reduced = rgb.quantize(
        colors=colors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE,
    ).convert("RGB")

    after = chromatic_pixels(np.asarray(reduced), chroma_min, value_min)
    return reduced, Guard(before, after)


def save(img: Image.Image, path: str | Path) -> Path:
    """Write a PNG, creating parent directories."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, format="PNG", optimize=True)
    return out
