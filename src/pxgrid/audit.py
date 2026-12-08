"""Grid forensics for AI-generated pixel-art frames.

The question this module answers: is an image actually drawn on a pixel grid,
or is it a high-resolution illustration that merely *looks* pixelated?

The answer decides whether nearest-neighbour downsampling is safe or silently
destructive. On a true grid, every colour block is NxN and nearest sampling
lands exactly on block boundaries. On a pixel-*styled* illustration — 50k+ unique
colours, anti-aliased outlines, one-pixel runs everywhere — the same downsample
averages across the fake grid and turns crisp edges into mush.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

#: A real palette image stays well under this. A 4-bit or 16-bit indexed image
#: uses 16 or 256 entries; even rich hand-painted pixel art lands in the low
#: thousands. Anything above this is a smooth illustration wearing a pixel costume.
TRUE_GRID_MAX_COLORS = 4096

#: Share of colour runs that must sit on the modal pitch before an integer
#: upscale is believed. A true x4 upscale scores close to 1.0.
PITCH_SHARE_MIN = 0.5


@dataclass(frozen=True)
class Audit:
    """Measurements for a single image."""

    width: int
    height: int
    colors: int
    pitch_x: int
    pitch_y: int
    pitch_share: float
    unit_ratio: float
    chromatic_pixels: int
    verdict: str

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @property
    def is_true_grid(self) -> bool:
        """Integer-upscaled pixel art: nearest resampling is exact."""
        return self.verdict == "true-grid"

    @property
    def on_grid(self) -> bool:
        """Any genuine pixel grid, including native-resolution art."""
        return self.verdict != "pixel-styled-illustration"

    @property
    def recommendation(self) -> str:
        return RECOMMENDATIONS[self.verdict]


RECOMMENDATIONS = {
    "true-grid": "nearest, whole steps only",
    "native-grid": "already 1:1, do not resample",
    "pixel-styled-illustration": "one smooth resample, never quantize",
}


def load(path: str | Path) -> Image.Image:
    """Open an image and normalise it to RGB."""
    return Image.open(path).convert("RGB")


def as_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"))


def unique_colors(a: np.ndarray) -> int:
    """Count distinct RGB triples. A true 16-bit palette image has dozens."""
    flat = a.reshape(-1, a.shape[-1])
    return int(np.unique(flat, axis=0).shape[0])


def run_stats(a: np.ndarray, axis: int) -> tuple[int, float, float]:
    """Return ``(modal_pitch, unit_ratio, pitch_share)`` along ``axis``.

    ``modal_pitch`` is the most common colour-run length of two or more — i.e.
    how many source pixels wide one apparent pixel block is.
    ``unit_ratio`` is the share of runs exactly one pixel long.
    ``pitch_share`` is the share of runs sitting on ``modal_pitch``.
    """
    if a.shape[0] < 2 or a.shape[1] < 2:
        return 1, 1.0, 0.0

    if axis == 1:
        same = np.all(a[:, 1:] == a[:, :-1], axis=-1)
    else:
        same = np.all(a[1:] == a[:-1], axis=-1)

    # A fresh column/row of False seeds a run boundary before every line, so a
    # flat row never merges into the row above it.
    pad = list(same.shape)
    pad[axis] = 1
    same = np.concatenate([np.zeros(pad, dtype=bool), same], axis=axis)

    # Runs must be read along the axis they were measured on: a flat row is one
    # run per column, not one run per row.
    flat = (same.T if axis == 0 else same).ravel()

    starts = np.flatnonzero(~flat)
    if starts.size == 0 or starts[0] != 0:
        return 1, 1.0, 0.0

    lengths = np.diff(np.append(starts, flat.size))
    counts = np.bincount(lengths)
    total = int(counts.sum())

    unit_ratio = float(counts[1] / total) if total else 1.0
    modal_pitch = 1
    pitch_share = 0.0
    if counts.size > 2:
        modal_pitch = int(np.argmax(counts[2:])) + 2
        pitch_share = float(counts[modal_pitch] / total)
    return modal_pitch, unit_ratio, pitch_share


def chromatic_pixels(a: np.ndarray, chroma_min: int = 60, value_min: int = 90) -> int:
    """Count strongly saturated, reasonably bright pixels.

    Use this as a *survival check* on one image before and after a processing
    step: a saturated accent colour (a red prop, a traffic light) is the first
    thing palette quantisation destroys. It is a measurement, not a classifier —
    a sunset sky or a traffic-light-heavy street will read high, and a
    quantiser can even raise the count by pushing colours apart.
    """
    hi = a.max(axis=-1).astype(np.int16)
    lo = a.min(axis=-1).astype(np.int16)
    return int(np.count_nonzero(((hi - lo) >= chroma_min) & (hi >= value_min)))


def verdict_for(colors: int, pitch: int, pitch_share: float) -> str:
    """Classify an image from its run structure, then fall back to palette size.

    Grid evidence wins over palette size: an honest x8 upscale that picked up
    JPEG noise along the way is still a grid. Measured on AI pixel-styled
    output, consistent-grid images score 0.9-1.0 here and fake-grid images
    score 0.1-0.25, so the two do not overlap in practice.
    """
    if pitch >= 2 and pitch_share >= PITCH_SHARE_MIN:
        return "true-grid"
    if colors > TRUE_GRID_MAX_COLORS:
        return "pixel-styled-illustration"
    return "native-grid"


def audit(img: Image.Image, chroma_min: int = 60, value_min: int = 90) -> Audit:
    """Measure one image."""
    a = as_array(img)
    pitch_x, ratio_x, share_x = run_stats(a, axis=1)
    pitch_y, ratio_y, share_y = run_stats(a, axis=0)
    colors = unique_colors(a)
    pitch = min(pitch_x, pitch_y)
    pitch_share = round(min(share_x, share_y), 4)
    unit_ratio = round((ratio_x + ratio_y) / 2, 4)
    return Audit(
        width=int(a.shape[1]),
        height=int(a.shape[0]),
        colors=colors,
        pitch_x=pitch_x,
        pitch_y=pitch_y,
        pitch_share=pitch_share,
        unit_ratio=unit_ratio,
        chromatic_pixels=chromatic_pixels(a, chroma_min, value_min),
        verdict=verdict_for(colors, pitch, pitch_share),
    )


def audit_path(path: str | Path, chroma_min: int = 60, value_min: int = 90) -> Audit:
    return audit(load(path), chroma_min=chroma_min, value_min=value_min)
