"""Audit and normalize AI-generated pixel-art frames for video pipelines."""

from __future__ import annotations

from .audit import (
    PITCH_SHARE_MIN,
    RECOMMENDATIONS,
    TRUE_GRID_MAX_COLORS,
    Audit,
    as_array,
    audit,
    audit_path,
    chromatic_pixels,
    load,
    run_stats,
    unique_colors,
    verdict_for,
)
from .normalize import FULL_HD, Guard, quantize, save, snap_grid, to_size

__version__ = "0.1.0"

__all__ = [
    "FULL_HD",
    "PITCH_SHARE_MIN",
    "RECOMMENDATIONS",
    "TRUE_GRID_MAX_COLORS",
    "Audit",
    "Guard",
    "__version__",
    "as_array",
    "audit",
    "audit_path",
    "chromatic_pixels",
    "load",
    "quantize",
    "run_stats",
    "save",
    "snap_grid",
    "to_size",
    "unique_colors",
    "verdict_for",
]
