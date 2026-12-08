"""Tests for :mod:`pxgrid.normalize`."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from pxgrid.normalize import (
    FULL_HD,
    Guard,
    quantize,
    save,
    snap_grid,
    to_size,
)


def smooth_source(width: int = 272, height: int = 153) -> Image.Image:
    """A non-grid source: every pixel differs, like an AI pixel-styled frame."""
    x = np.linspace(20, 235, width, dtype=np.uint8)
    y = np.linspace(10, 200, height, dtype=np.uint8)
    r = np.tile(x, (height, 1))
    g = np.tile(y.reshape(-1, 1), (1, width))
    b = ((r.astype(np.int16) + g.astype(np.int16)) // 2).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=-1))


class ToSizeTests(unittest.TestCase):
    def test_resamples_to_exact_size(self) -> None:
        out = to_size(smooth_source(), FULL_HD)
        self.assertEqual(out.size, (1920, 1080))

    def test_no_op_when_already_target(self) -> None:
        src = Image.new("RGB", FULL_HD, (10, 20, 30))
        out = to_size(src, FULL_HD)
        self.assertEqual(out.size, FULL_HD)
        self.assertIsNot(out, src)

    def test_unknown_resampler_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            to_size(smooth_source(), FULL_HD, resample="bogus")


class SnapGridTests(unittest.TestCase):
    def test_output_is_exact_and_block_aligned(self) -> None:
        out = snap_grid(smooth_source(), base_width=480, size=FULL_HD)
        self.assertEqual(out.size, FULL_HD)

        a = np.asarray(out)
        base = np.asarray(
            smooth_source().resize((480, 270), Image.Resampling.BOX)
        )
        # Every 4x4 tile must be one flat colour copied from the base grid.
        for by, bx in ((0, 0), (37, 120), (269, 479)):
            tile = a[by * 4:by * 4 + 4, bx * 4:bx * 4 + 4].reshape(-1, 3)
            self.assertTrue(
                (tile == base[by, bx]).all(),
                f"tile at base ({by},{bx}) is not flat",
            )

    def test_rejects_zero_base_width(self) -> None:
        with self.assertRaises(ValueError):
            snap_grid(smooth_source(), base_width=0)


class QuantizeTests(unittest.TestCase):
    def test_reduces_colour_count(self) -> None:
        out, guard = quantize(smooth_source(), colors=16)
        self.assertLessEqual(len(out.getcolors(maxcolors=1 << 16) or []), 16)
        self.assertIsInstance(guard, Guard)
        self.assertGreater(guard.before, 0)
        # A quantiser can shift colours apart and raise the count, so the guard
        # only promises to detect total loss, not preservation.
        self.assertGreaterEqual(guard.lost, 0)

    def test_guard_reports_already_lost_accent(self) -> None:
        self.assertTrue(Guard(100, 40).kept)
        self.assertFalse(Guard(100, 0).kept)
        self.assertTrue(Guard(0, 0).kept, "no accent to lose is not a failure")
        self.assertEqual(Guard(100, 40).lost, 60)

    def test_rejects_tiny_palette(self) -> None:
        with self.assertRaises(ValueError):
            quantize(smooth_source(), colors=1)


class SaveTests(unittest.TestCase):
    def test_creates_parent_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "nested" / "deeper" / "frame.png"
            written = save(Image.new("RGB", (8, 8), (1, 2, 3)), dst)
            self.assertTrue(written.exists())
            with Image.open(written) as opened:
                self.assertEqual(opened.size, (8, 8))


if __name__ == "__main__":
    unittest.main()
